"""Local SWM wrapper for an image-based OGBench AntSoccer environment.

OGBench ships AntSoccer (``antsoccer-arena-v0`` / ``antsoccer-medium-v0``) with
state observations only. This wrapper builds the same MuJoCo task,
``make_maze_env('ant', 'ball', ...)``, with ``ob_type='pixels'`` so that it can
be recorded like the visual AntMaze and HumanoidMaze environments.

Task definition (unchanged from OGBench ``BallEnv``): the episode is a success
when the BALL is within ``goal_tol`` (0.5) of the goal xy. The position of the
ant does not matter.

Layout of the simulator state: ``qpos`` has 22 entries (ant 15, ball free joint
7) and ``qvel`` has 20 entries (ant 14, ball 6).
"""

import mujoco
import numpy as np

from stable_worldmodel.envs.ogbench.locomaze_env import LocomazeEnv
from stable_worldmodel.envs.ogbench.pointmaze_env import PointMazeEnv


ANT_NQ = 15
ANT_NV = 14

# Episode modes, recorded as ``info['soccer_mode']``.
MODE_UNKNOWN = -1  # task not sampled by this wrapper (e.g. an OGBench task_id)
MODE_STITCH_NAVIGATE = 0  # 'stitch': the ant only walks to the goal
MODE_STITCH_DRIBBLE = 1  # 'stitch': the ball starts at the ant, dribble only
MODE_NAVIGATE = 2  # 'navigate': walk to the ball, then dribble, repeatedly

# Expert that produced an action, recorded as ``info['phase']``.
PHASE_LOCO = 0.0
PHASE_BALL = 1.0


class AntSoccerEnv(LocomazeEnv):
    """AntSoccer wrapper with pixel observations and ball/goal info.

    Extra ``info`` keys on top of the AntMaze ones (``xy`` is the ant):

    - ``ball_xy``: xy of the ball.
    - ``goal_xy`` / ``goal_ij``: where the ball has to go.
    - ``ball_goal_dist``: distance that defines success (<= ``goal_tol``).
    - ``ball_init_ij``: cell the ball started in.
    - ``ball_px`` / ``ball_in_view``: where the ball centre projects in the
      camera image and whether that is inside the frame. The 'back' camera
      follows the ant, so the ball is only in the picture when it is near the
      ant. This is a geometric test; it ignores occlusion.
    - ``soccer_mode``: episode mode (see ``MODE_*``).
    - ``phase``: which expert produced the action (set by the collection
      policy, aligned with ``action``).
    - ``goal``: goal observation. OGBench places the ant AND the ball on the
      goal, which hides most of the ball under the ant in the 'back' view.
      ``goal_agent_offset`` moves the ant away from the goal for this image.

    ``proprio`` holds the ant only (29 values, as in AntMaze) unless
    ``proprio_includes_ball`` is set; ``qpos``/``qvel`` always hold the full
    simulator state.
    """

    def __init__(
        self,
        maze_type='arena',
        dataset_type=None,
        ob_type='pixels',
        width=64,
        height=64,
        camera_name='back',
        render_mode='rgb_array',
        goal_tol=None,
        goal_agent_offset=None,
        show_goal_marker=False,
        proprio_includes_ball=False,
        **kwargs,
    ):
        # LocomazeEnv.__init__ hard-codes maze_env_type='maze', so its body is
        # repeated here with maze_env_type='ball'.
        self._current_direction = np.full(2, np.nan, dtype=np.float32)
        self._current_phase = np.float32(np.nan)
        self._current_goal = None
        self._current_goal_rendered = None
        self._current_goal_info = {}
        self._current_init_ij = None
        self._current_goal_ij = None
        self._current_ball_init_ij = None
        self._current_mode = MODE_UNKNOWN
        self._task_rng = np.random.default_rng()
        self._dataset_type = dataset_type
        self._stitch_distance = 0  # unused: AntSoccer stitch has no distance
        self._goal_agent_offset = (
            None
            if goal_agent_offset is None
            else np.asarray(goal_agent_offset, dtype=np.float64).reshape(2)
        )
        self._proprio_includes_ball = bool(proprio_includes_ball)
        self._camera_name = camera_name
        self._frame_width = int(width)
        self._frame_height = int(height)
        PointMazeEnv.__init__(
            self,
            loco_env_type='ant',
            maze_env_type='ball',
            maze_type=maze_type,
            ob_type=ob_type,
            width=width,
            height=height,
            camera_name=camera_name,
            render_mode=render_mode,
            drop_goal=False,
            **kwargs,
        )
        if goal_tol is not None:
            self.env._goal_tol = float(goal_tol)
        self.env_name = 'AntSoccer'
        self.all_cells, self.vertex_cells = self._get_cells()
        self.env.all_cells = self.all_cells
        self.env.vertex_cells = self.vertex_cells
        if show_goal_marker and ob_type == 'pixels':
            self._install_goal_marker()

    # ------------------------------------------------------------------
    # Accessors used by the collection policy
    # ------------------------------------------------------------------

    @property
    def soccer_mode(self):
        return self._current_mode

    def set_current_phase(self, phase):
        self._current_phase = np.float32(phase)

    def get_ball_xy(self):
        return self.env.get_agent_ball_xy()[1]

    def sample_goal_ij(self):
        # OGBench's generate_antsoccer.py draws a new goal from all free cells.
        idx = self._task_rng.integers(len(self.all_cells))
        return tuple(self.all_cells[idx])

    def set_navigation_goal(self, goal_ij=None, goal_xy=None):
        if goal_xy is None:
            goal_xy = np.asarray(self.env.ij_to_xy(goal_ij), dtype=np.float64)
            if self.env._add_noise_to_goal:
                # Same distribution as MazeEnv.add_noise, from the seeded rng.
                scale = self.env._noise * self.env._maze_unit / 4
                goal_xy = goal_xy + self._task_rng.uniform(-scale, scale, 2)
        # Always pass goal_xy: MazeEnv.set_goal(goal_ij=...) writes None into
        # the target geom position when ob_type='states'.
        self.env.set_goal(goal_xy=np.asarray(goal_xy, dtype=np.float64))
        self._current_goal_ij = tuple(goal_ij) if goal_ij is not None else None
        self._current_goal = self._render_goal_observation()
        self._current_goal_info = {'goal': self._current_goal}

    def ball_pixel_coords(self):
        """Project the ball centre into the camera image.

        Returns ``(uv, in_view)``: pixel coordinates (u right, v down) and
        whether they fall inside the frame. Occlusion is not considered.
        """
        nan = np.full(2, np.nan, dtype=np.float32)
        if self._camera_name is None:
            return nan, False
        model, data = self.env.model, self.env.data
        cam_id = model.camera(self._camera_name).id
        cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
        rel = (data.body('ball').xpos - data.cam_xpos[cam_id]) @ cam_mat
        depth = -rel[2]
        if depth <= 1e-6:
            return nan, False
        focal = 0.5 * self._frame_height / np.tan(
            np.deg2rad(model.cam_fovy[cam_id]) / 2
        )
        u = 0.5 * self._frame_width + focal * rel[0] / depth
        v = 0.5 * self._frame_height - focal * rel[1] / depth
        in_view = (0 <= u < self._frame_width) and (0 <= v < self._frame_height)
        return np.array([u, v], dtype=np.float32), bool(in_view)

    # ------------------------------------------------------------------
    # Task sampling (port of OGBench data_gen_scripts/generate_antsoccer.py)
    # ------------------------------------------------------------------

    def _sample_task_info(self, dataset_type):
        if dataset_type not in ('navigate', 'stitch'):
            raise ValueError(
                f'Unsupported AntSoccer dataset_type: {dataset_type}. '
                "OGBench defines only 'navigate' and 'stitch'."
            )

        # Agent, ball and goal start in three different free cells.
        agent_idx, ball_idx, goal_idx = self._task_rng.choice(
            len(self.all_cells), 3, replace=False
        )
        agent_init_ij = tuple(self.all_cells[agent_idx])
        ball_init_ij = tuple(self.all_cells[ball_idx])
        goal_ij = tuple(self.all_cells[goal_idx])

        if dataset_type == 'navigate':
            mode = MODE_NAVIGATE
        elif self._task_rng.integers(2) == 0:
            mode = MODE_STITCH_NAVIGATE
        else:
            # In the dribble mode the ball starts in the agent's cell.
            mode = MODE_STITCH_DRIBBLE
            ball_init_ij = agent_init_ij

        self._current_mode = mode
        return {
            'agent_init_ij': agent_init_ij,
            'ball_init_ij': ball_init_ij,
            'goal_ij': goal_ij,
            'init_ij': agent_init_ij,  # read by LocomazeEnv bookkeeping
        }

    # ------------------------------------------------------------------
    # Goal rendering
    # ------------------------------------------------------------------

    def _render_goal_observation(self):
        qpos = self.env.data.qpos.copy()
        qvel = self.env.data.qvel.copy()
        goal_xy = np.asarray(self.env.cur_goal_xy, dtype=np.float64)
        agent_xy = goal_xy
        if self._goal_agent_offset is not None:
            agent_xy = goal_xy + self._goal_agent_offset
        self.env.set_agent_ball_xy(agent_xy, goal_xy)
        goal = self.env.get_ob()
        self.env.set_state(qpos, qvel)
        return goal

    def _install_goal_marker(self):
        """Draw the goal as a flat red disc in every rendered frame.

        OGBench shows the target geom only for state observations. The disc is
        added to the render scene (no model change, no collisions).
        """
        base = self.env
        rgba = np.array([0.96, 0.26, 0.33, 1.0], dtype=np.float32)

        def render():
            if base.custom_renderer is None:
                base.initialize_renderer()
            renderer = base.custom_renderer
            renderer.update_scene(base.data, camera=base.custom_camera)
            scene = renderer.scene
            if scene.ngeom < scene.maxgeom:
                radius = float(base._goal_tol)
                goal_xy = np.asarray(base.cur_goal_xy, dtype=np.float64)
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    size=np.array([radius, radius, 0.02]),
                    pos=np.array([goal_xy[0], goal_xy[1], 0.02]),
                    mat=np.eye(3).flatten(),
                    rgba=rgba,
                )
                scene.ngeom += 1
            return renderer.render()

        base.render = render

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def _add_proprio_info(self, info):
        qpos = self.env.data.qpos.copy()
        qvel = self.env.data.qvel.copy()
        info.setdefault('xy', self.env.get_xy().copy())
        info['qpos'] = qpos
        info['qvel'] = qvel
        if self._proprio_includes_ball:
            proprio = np.concatenate([qpos, qvel])
        else:
            proprio = np.concatenate([qpos[:ANT_NQ], qvel[:ANT_NV]])
        info['proprio'] = proprio.astype(np.float32)

    def _add_task_info(self, info):
        super()._add_task_info(info)
        _, ball_xy = self.env.get_agent_ball_xy()
        goal_xy = np.asarray(self.env.cur_goal_xy, dtype=np.float64)
        ball_px, in_view = self.ball_pixel_coords()
        ball_init_ij = (
            self._current_ball_init_ij
            if self._current_ball_init_ij is not None
            else (-1, -1)
        )
        info['ball_xy'] = ball_xy
        info['ball_goal_dist'] = np.float32(np.linalg.norm(ball_xy - goal_xy))
        info['ball_init_ij'] = np.asarray(ball_init_ij, dtype=np.int32)
        info['ball_px'] = ball_px
        info['ball_in_view'] = np.float32(in_view)
        info['soccer_mode'] = np.int32(self._current_mode)
        info['phase'] = np.float32(self._current_phase)

    def reset(self, *, seed=None, options=None):
        self._current_phase = np.float32(np.nan)
        self._current_mode = MODE_UNKNOWN
        obs, info = super().reset(seed=seed, options=options)

        # BallEnv task infos always carry these three cells, whether the task
        # was sampled here or is one of OGBench's evaluation tasks.
        task_info = self.env.cur_task_info or {}
        self._current_init_ij = tuple(task_info['agent_init_ij'])
        self._current_ball_init_ij = tuple(task_info['ball_init_ij'])
        self._current_goal_ij = tuple(task_info['goal_ij'])

        if self._goal_agent_offset is not None:
            self._current_goal = self._render_goal_observation()
            info['goal'] = self._current_goal

        self._add_task_info(info)
        return obs, info
