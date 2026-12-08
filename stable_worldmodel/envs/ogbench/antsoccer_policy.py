"""Policy for collecting OGBench AntSoccer datasets.

Port of OGBench ``data_gen_scripts/generate_antsoccer.py``. Two restored SAC
experts drive the ant:

- the directional locomotion expert (``experts/ant``, also used for AntMaze)
  walks the ant toward a target xy;
- the ball expert (``experts/antball``) dribbles the ball toward a goal xy.

``navigate``: walk to the ball while it is more than 2 units away, otherwise
dribble it to the goal; when the ball reaches the goal a new goal is drawn;
when the ant has stayed within 2 units for 150 steps it first walks to a random
cell. ``stitch``: each episode is either walk-to-goal only or dribble only
(the environment decides at reset and reports it as ``soccer_mode``).

Gaussian noise (0.2) is added to every action, which is then clipped to
``[-1, 1]``.
"""

import glob
import json
import os
from pathlib import Path

import numpy as np

from stable_worldmodel.envs.ogbench.antmaze_policy import (
    _ensure_distrax_shim,
    _ensure_ml_collections_shim,
    _find_wrapped_env_with_attr,
)
from stable_worldmodel.envs.ogbench.antsoccer_env import (
    ANT_NQ,
    ANT_NV,
    MODE_STITCH_DRIBBLE,
    MODE_STITCH_NAVIGATE,
    PHASE_BALL,
    PHASE_LOCO,
)
from stable_worldmodel.policy import BasePolicy


class AntSoccerExplorePolicy(BasePolicy):
    """Reproduce OGBench's AntSoccer data-generation behaviour."""

    action_aligned_info_keys = ('direction', 'phase')

    # Constants from generate_antsoccer.py.
    BALL_SWITCH_DIST = 2.0  # dribble when the ant is this close to the ball
    MAX_BALL_GOAL_DIST = 10.0  # arena: the ball expert was trained up to here
    STUCK_WINDOW = 150
    STUCK_RADIUS = 2.0
    VIRTUAL_GOAL_TOL = 0.5

    def __init__(
        self,
        dataset_type='navigate',
        loco_restore_path=None,
        loco_restore_epoch=400000,
        ball_restore_path=None,
        ball_restore_epoch=12000000,
        noise=None,
        seed=0,
        **kwargs,
    ):
        if loco_restore_path is None:
            loco_restore_path = os.path.join(
                os.environ['HJEPA_HOME'], 'ogbench_experts/ant'
            )
        if ball_restore_path is None:
            ball_restore_path = os.path.join(
                os.environ['HJEPA_HOME'], 'ogbench_experts/antball'
            )
        super().__init__(**kwargs)
        if dataset_type not in {'navigate', 'stitch'}:
            raise ValueError(
                f'Unsupported AntSoccer dataset_type: {dataset_type}'
            )

        self.type = f'antsoccer_{dataset_type}'
        self.dataset_type = dataset_type
        self.loco_restore_path = loco_restore_path
        self.loco_restore_epoch = loco_restore_epoch
        self.ball_restore_path = ball_restore_path
        self.ball_restore_epoch = ball_restore_epoch
        self.noise = 0.2 if noise is None else noise
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.loco_actor_fn = None
        self.ball_actor_fn = None
        # Counters for diagnostics.
        self.num_goal_resamples = 0
        self.num_virtual_goals = 0

    def set_seed(self, seed):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def set_env(self, env):
        self.env = env
        self._wrapped_envs = list(self.env.unwrapped.envs)
        self._base_envs = [env.unwrapped for env in self._wrapped_envs]
        self._soccer_envs = [
            _find_wrapped_env_with_attr(env, 'set_current_phase')
            for env in self._wrapped_envs
        ]
        if any(env is None for env in self._soccer_envs):
            raise RuntimeError(
                f'{self.__class__.__name__} requires AntSoccerEnv environments.'
            )

        example_env = self._base_envs[0]
        self._is_arena = example_env._maze_type == 'arena'
        self._virtual_goals = [None] * self.env.num_envs
        self._xy_history = [[] for _ in range(self.env.num_envs)]

        state_ob = np.asarray(example_env.get_ob(ob_type='states'))
        nq, nv = example_env.model.nq, example_env.model.nv
        if state_ob.shape[0] != nq + nv or nq != ANT_NQ + 7 or nv != ANT_NV + 6:
            raise RuntimeError(
                f'Unexpected AntSoccer state layout: ob {state_ob.shape}, '
                f'nq {nq}, nv {nv}.'
            )
        self._nq = nq
        example_action = example_env.action_space.sample()
        # Locomotion expert input: ant qpos without xy (13), ant qvel (14),
        # unit direction (2).
        self.loco_actor_fn = self._load_actor(
            self.loco_restore_path,
            self.loco_restore_epoch,
            (ANT_NQ - 2) + ANT_NV + 2,
            example_action,
        )
        # Ball expert input: ant qpos without xy (13), ball qpos without xy
        # (5), all qvel (20), ball - ant (2), goal - ball (2).
        self.ball_actor_fn = self._load_actor(
            self.ball_restore_path,
            self.ball_restore_epoch,
            (ANT_NQ - 2) + 5 + nv + 2 + 2,
            example_action,
        )

    def _load_actor(self, restore_path, restore_epoch, ob_dim, example_action):
        _ensure_ml_collections_shim()
        _ensure_distrax_shim()
        from stable_worldmodel.envs.ogbench.sac_expert import (
            SACAgent,
            restore_agent,
            supply_rng,
        )

        restore_path = str(Path(restore_path).expanduser())
        candidates = glob.glob(restore_path)
        if len(candidates) != 1:
            raise FileNotFoundError(
                'Expected exactly one OGBench expert directory from '
                f'restore_path={restore_path}, found {candidates}. '
                'The AntSoccer experts are experts/ant and experts/antball in '
                'the OGBench experts archive.'
            )

        flags_path = Path(candidates[0]) / 'flags.json'
        if not flags_path.exists():
            raise FileNotFoundError(f'Missing OGBench expert config: {flags_path}')
        with flags_path.open() as f:
            agent_config = json.load(f)['agent']

        agent = SACAgent.create(
            self.seed,
            np.zeros(ob_dim),
            example_action,
            agent_config,
        )
        agent = restore_agent(agent, restore_path, restore_epoch)
        return supply_rng(agent.sample_actions, rng=agent.rng)

    def reset(self):
        if getattr(self, '_virtual_goals', None) is None:
            return
        for env_idx in range(len(self._virtual_goals)):
            self.reset_env(env_idx)

    def reset_env(self, env_idx):
        self._virtual_goals[env_idx] = None
        self._xy_history[env_idx] = []

    @staticmethod
    def _info_scalar(info_dict, key, env_idx):
        return np.asarray(info_dict[key][env_idx]).reshape(-1)[0]

    def _loco_action(self, env, ob, target_xy):
        """Action that walks the ant toward ``target_xy``."""
        agent_xy = ob[:2]
        if not self._is_arena:
            # In a real maze, head for the oracle subgoal instead.
            target_xy, _ = env.get_oracle_subgoal(agent_xy, target_xy)
        goal_dir = np.asarray(target_xy, dtype=np.float64) - agent_xy
        goal_dir = goal_dir / (np.linalg.norm(goal_dir) + 1e-6)
        agent_ob = np.concatenate(
            [ob[2:ANT_NQ], ob[self._nq : self._nq + ANT_NV], goal_dir]
        )
        action = self.loco_actor_fn(agent_ob, temperature=0)
        return action, goal_dir, PHASE_LOCO

    def _ball_action(self, env, ob, agent_xy, ball_xy, goal_xy):
        """Action that dribbles the ball toward ``goal_xy``."""
        if self._is_arena:
            dist = np.linalg.norm(goal_xy - ball_xy)
            if dist > self.MAX_BALL_GOAL_DIST:
                # The ball expert was not trained for far goals: aim at a
                # virtual goal 10 units from the ball.
                goal_xy = (
                    ball_xy
                    + self.MAX_BALL_GOAL_DIST * (goal_xy - ball_xy) / dist
                )
        else:
            goal_xy, _ = env.get_oracle_subgoal(ball_xy, goal_xy)
        goal_xy = np.asarray(goal_xy, dtype=np.float64)
        agent_ob = np.concatenate(
            [
                ob[2:ANT_NQ],
                ob[ANT_NQ + 2 :],
                ball_xy - agent_xy,
                goal_xy - ball_xy,
            ]
        )
        action = self.ball_actor_fn(agent_ob, temperature=0)
        direction = goal_xy - ball_xy
        direction = direction / (np.linalg.norm(direction) + 1e-6)
        return action, direction, PHASE_BALL

    def _post_step_update(self, info_dict, env_idx, env, agent_xy, step_idx):
        """Bookkeeping that generate_antsoccer.py does after ``env.step``."""
        virtual_goal = self._virtual_goals[env_idx]
        if (
            virtual_goal is not None
            and np.linalg.norm(virtual_goal - agent_xy) <= self.VIRTUAL_GOAL_TOL
        ):
            self._virtual_goals[env_idx] = None

        if self.dataset_type != 'navigate':
            return

        if float(self._info_scalar(info_dict, 'success', env_idx)) > 0.0:
            # The ball reached the goal: draw a new goal.
            soccer_env = self._soccer_envs[env_idx]
            soccer_env.set_navigation_goal(goal_ij=soccer_env.sample_goal_ij())
            self.num_goal_resamples += 1

        # Upstream: `step > 150` with `step` counted before the increment, and
        # the window holds the 150 observations before the previous one.
        history = self._xy_history[env_idx]
        window = history[-(self.STUCK_WINDOW + 1) : -1]
        if (
            step_idx - 1 > self.STUCK_WINDOW
            and self._virtual_goals[env_idx] is None
            and len(window) == self.STUCK_WINDOW
            and np.linalg.norm(np.asarray(window) - agent_xy, axis=1).max()
            <= self.STUCK_RADIUS
        ):
            cell = env.all_cells[self.rng.integers(len(env.all_cells))]
            self._virtual_goals[env_idx] = np.array(env.ij_to_xy(cell))
            self.num_virtual_goals += 1

    def get_action(self, info_dict, **kwargs):
        if self.loco_actor_fn is None or self.ball_actor_fn is None:
            raise RuntimeError(f'{self.__class__.__name__} actors are not loaded.')

        actions = np.zeros(self.env.action_space.shape, dtype=np.float32)
        for i, env in enumerate(self._base_envs):
            step_idx = int(self._info_scalar(info_dict, 'step_idx', i))
            if step_idx == 0:
                self.reset_env(i)

            ob = np.asarray(env.get_ob(ob_type='states'))
            agent_xy, ball_xy = env.get_agent_ball_xy()
            if step_idx > 0:
                self._post_step_update(info_dict, i, env, agent_xy, step_idx)
            self._xy_history[i].append(agent_xy)
            del self._xy_history[i][: -(self.STUCK_WINDOW + 1)]
            goal_xy = np.array(env.cur_goal_xy, dtype=np.float64)

            if self.dataset_type == 'navigate':
                virtual_goal = self._virtual_goals[i]
                if virtual_goal is not None:
                    out = self._loco_action(env, ob, virtual_goal)
                elif np.linalg.norm(agent_xy - ball_xy) > self.BALL_SWITCH_DIST:
                    out = self._loco_action(env, ob, ball_xy)
                else:
                    out = self._ball_action(env, ob, agent_xy, ball_xy, goal_xy)
            else:
                mode = int(self._soccer_envs[i].soccer_mode)
                if mode == MODE_STITCH_NAVIGATE:
                    out = self._loco_action(env, ob, goal_xy)
                elif mode == MODE_STITCH_DRIBBLE:
                    out = self._ball_action(env, ob, agent_xy, ball_xy, goal_xy)
                else:
                    raise RuntimeError(
                        "The 'stitch' policy needs an AntSoccerEnv created "
                        "with dataset_type='stitch'."
                    )

            action, direction, phase = out
            self._soccer_envs[i].set_current_direction(direction)
            self._soccer_envs[i].set_current_phase(phase)

            action = np.array(action, dtype=np.float32, copy=True)
            action += self.rng.normal(0, self.noise, action.shape).astype(
                np.float32
            )
            actions[i] = np.clip(action, -1, 1)

        return actions
