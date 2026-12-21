"""Checks for the OGBench Scene evaluation environment (swm/OGBScene-v0), Dec 1.

usage (one stage per process):
  sc_checks.py h5                      keys and basic statistics of the validation file            (CPU)
  sc_checks.py env                     build SceneEnv with state observations, info keys, layout  (CPU)
  sc_checks.py replay                  set a recorded state, step recorded actions, compare        (CPU)
  sc_checks.py success                 the success test on (start, goal) pairs and at the tolerance (CPU)
  sc_checks.py tasks <file.pt>         format of a task file and open-loop replay of every task    (CPU)
  sc_checks.py cubefile                keys of the Cube task file, for comparison                  (CPU)
  sc_checks.py world <file.pt> stub    full evaluator path, renderer replaced by black frames      (CPU)
  sc_checks.py world <file.pt> real N  full evaluator path with rendering, N environments          (GPU)
  sc_checks.py probe                   render one trivial frame (is EGL usable?)                   (GPU)
  sc_checks.py render <out_dir>        render dataset states, compare with the stored frames       (GPU)
  sc_checks.py taskrender <file.pt> <out_dir>   render start and goal of tasks, compare            (GPU)
"""
import os
import sys
import time
import traceback

import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=220)
HOME = os.environ.get('HJEPA_HOME', '/scratch/js16012/hjepa_home')
VAL = f'{HOME}/visual_scene_play_val.h5'
REPO = '/scratch/js16012/H-JEPA_official'
SCALE = 4


def attempt(name, fn):
    print(f'--- {name}', flush=True)
    try:
        fn()
    except Exception:
        traceback.print_exc()
        print(f'CHECK_FAIL {name}', flush=True)


def load_columns(keys=('qpos', 'qvel', 'button_states', 'action')):
    import h5py

    with h5py.File(VAL, 'r') as f:
        cols = {k: f[k][:] for k in keys}
        cols['ep_len'] = f['ep_len'][:]
        cols['ep_offset'] = f['ep_offset'][:]
    return cols


def load_frames(rows):
    import h5py

    with h5py.File(VAL, 'r') as f:
        return np.stack([f['pixels'][int(r)] for r in rows])


def make_env(**kwargs):
    from stable_worldmodel.envs.ogbench.scene_env import SceneEnv

    env = SceneEnv(**kwargs)
    env.reset()
    return env


def groups_of(env):
    """qpos index groups: arm, gripper, cube position, cube quaternion, button joints, drawer, window."""
    lay = env.qpos_layout
    arm = [int(i) for i in env.model.jnt_qposadr[env._arm_joint_ids]]
    cube0 = lay['block_pos'].start
    gripper = [i for i in range(cube0) if i not in arm]
    return {
        'arm': arm,
        'gripper': gripper,
        'cube_pos': list(range(lay['block_pos'].start, lay['block_pos'].stop)),
        'cube_quat': list(range(lay['block_quat'].start, lay['block_quat'].stop)),
        'button_joint': list(lay['buttons']),
        'drawer': [lay['drawer']],
        'window': [lay['window']],
    }


def qpos_errors(env, groups, recorded):
    """max abs error per group between the simulator qpos and a recorded qpos."""
    cur = env.data.qpos
    out = {}
    for name, idx in groups.items():
        a, b = cur[idx], recorded[idx].astype(np.float64)
        if name == 'cube_quat':
            out[name] = float(min(np.abs(a - b).max(), np.abs(a + b).max()))
        else:
            out[name] = float(np.abs(a - b).max())
    return out


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    return f'median {np.median(v):.2e} p95 {np.percentile(v, 95):.2e} max {v.max():.2e}'


def change_flags(cols, lay, rows, horizon):
    q = cols['qpos']
    b = np.rint(cols['button_states']).astype(int)
    r0, r1 = rows, rows + horizon
    cube = np.linalg.norm(q[r1][:, lay['block_pos']] - q[r0][:, lay['block_pos']], axis=1)
    drawer = np.abs(q[r1, lay['drawer']] - q[r0, lay['drawer']])
    window = np.abs(q[r1, lay['window']] - q[r0, lay['window']])
    button = np.any(b[r1] != b[r0], axis=1)
    return cube, drawer, window, button


def sample_rows(cols, rng, n, horizon, margin=1):
    """n random rows (global index) with `horizon` valid steps after them inside the episode."""
    eps = rng.integers(0, len(cols['ep_len']), size=n)
    out = []
    for e in eps:
        length = int(cols['ep_len'][e])
        t = int(rng.integers(margin, length - 1 - horizon - margin))
        out.append(int(cols['ep_offset'][e]) + t)
    return np.asarray(out, dtype=np.int64)


# ----------------------------------------------------------------------------- CPU stages


def stage_h5():
    import h5py

    with h5py.File(VAL, 'r') as f:
        print('H5', VAL)
        print('H5_KEYS', {k: (f[k].shape, str(f[k].dtype)) for k in f.keys()})
        print('H5_ATTRS', dict(f.attrs))
        ep_len, ep_off = f['ep_len'][:], f['ep_offset'][:]
        print(f'episodes {len(ep_len)} length min/max {ep_len.min()}/{ep_len.max()} rows {int(ep_len.sum())}')
        act = f['action'][:]
        print(f'action min {act.min(0)} max {act.max(0)} | non-finite rows {int((~np.isfinite(act)).any(1).sum())}')
        last = ep_off + ep_len - 1
        print(f'action on the last row of an episode: finite {bool(np.isfinite(act[last]).all())} abs mean {np.abs(act[last]).mean():.3f} (other rows {np.abs(act).mean():.3f})')
        bs = f['button_states'][:]
        print(f'button_states values {np.unique(bs)} | share of rows with state 1: {bs.mean(0)} | toggles per episode {np.abs(np.diff(bs, axis=0)).sum() / len(ep_len):.1f}')
        q, v, ob = f['qpos'][:2000], f['qvel'][:2000], f['observation'][:2000]
        print(f'observation == [qpos, qvel, button_states]: {bool(np.array_equal(ob, np.concatenate([q, v, bs[:2000]], 1)))}')
        px = f['pixels'][:200]
        print(f'pixels[:200] mean per channel {px.reshape(-1, 3).mean(0)} | mean abs change between consecutive rows {np.abs(np.diff(px.astype(np.int16), axis=0)).mean():.2f}')
        term = f['terminated'][:]
        print(f'terminated rows {int(term.sum())}, all on last rows: {bool(term[last].all() and term.sum() == len(last))}')


def stage_env():
    import gymnasium as gym
    import mujoco
    import stable_worldmodel  # noqa: F401  (registers swm/OGBScene-v0)

    t0 = time.time()
    env = make_env()
    print(f'ENV direct SceneEnv() built and reset in {time.time() - t0:.1f}s | mujoco {mujoco.__version__} gymnasium {gym.__version__}')
    m = env.model
    print(f'ENV nq {m.nq} nv {m.nv} na {m.na} nu {m.nu} nmocap {m.nmocap} | physics dt {m.opt.timestep} control steps {env._n_steps}')
    print('ENV qpos layout', env.qpos_layout)
    print('ENV groups', groups_of(env))
    print(f'ENV mode {env._mode} ob_type {env._ob_type} pixel_look {env._pixel_look} visualize_info {env._visualize_info} terminate_at_goal {env._terminate_at_goal} success_timing {env._success_timing}')
    try:
        print('ENV joint names in qpos order', [m.joint(int(j)).name for j in np.argsort(m.jnt_qposadr)])
        arm_rgba = {name: np.round(m.material(name).rgba, 3).tolist() for name in ('ur5e/robotiq/black', 'ur5e/robotiq/pad_gray', 'ur5e/linkgray')}
        print('ENV arm material rgba (pixel look: purple gripper, alpha 0.1 / 0.5):', arm_rgba)
        print('ENV cameras', [m.camera(i).name for i in range(m.ncam)])
    except Exception:
        traceback.print_exc()

    ob, info = env.reset()
    ob2, reward, terminated, truncated, info2 = env.step(np.zeros(5, dtype=np.float32))
    print(f'ENV observation shape {ob.shape} dtype {ob.dtype} | reward {reward} terminated {terminated!r} ({type(terminated).__name__}) truncated {truncated!r}')
    k1, k2 = set(info), set(info2)
    print(f'ENV info keys: reset {len(k1)} step {len(k2)} | only at reset {sorted(k1 - k2)} | only at step {sorted(k2 - k1)}')
    print('ENV info keys', sorted(k1))
    bad = [k for k in info if info[k] is None]
    print('ENV info values that are None:', bad)
    print('ENV info types', {k: (type(v).__name__, getattr(v, 'shape', None)) for k, v in info2.items() if k.startswith(('success', 'privileged/target', 'button', 'env_name', 'target'))})

    t0 = time.time()
    genv = gym.make('swm/OGBScene-v0', max_episode_steps=60, env_type='scene', ob_type='states', multiview=False, width=64, height=64, visualize_info=False, terminate_at_goal=True)
    ob, info = genv.reset()
    out = genv.step(genv.action_space.sample())
    print(f'ENV gym.make(swm/OGBScene-v0) ok in {time.time() - t0:.1f}s | class {type(genv.unwrapped).__name__} | spec max_episode_steps {genv.spec.max_episode_steps} | has variation_space {hasattr(genv.unwrapped, "variation_space")}')
    for name in ('set_state', 'set_goal_state', 'render_state', 'render_goal', 'render_multiview', 'goal_successes'):
        assert callable(getattr(genv.unwrapped, name)), name
    t0 = time.time()
    for _ in range(100):
        env.step(env.action_space.sample())
    print(f'ENV time per step {(time.time() - t0) * 10:.2f} ms (direct, state observations)')
    print('ENV_OK')


def stage_replay():
    cols = load_columns()
    q, v, b, a = cols['qpos'], cols['qvel'], cols['button_states'], cols['action']
    env = make_env()
    groups = groups_of(env)
    lay = env.qpos_layout
    rng = np.random.default_rng(0)

    # 1. One recorded action from a recorded state, against the next recorded state.
    rows = sample_rows(cols, rng, 400, horizon=2, margin=2)
    step_size = {name: [] for name in groups}
    for shift, label in ((0, 'action[t]'), (1, 'action[t+1]'), (-1, 'action[t-1]')):
        use = rows if shift == 0 else rows[:120]
        errs = {name: [] for name in groups}
        vel_err, total, button_bad = [], [], 0
        for r in use:
            env.set_state(q[r], v[r], b[r])
            env.step(a[r + shift])
            e = qpos_errors(env, groups, q[r + 1])
            for name in groups:
                errs[name].append(e[name])
                if shift == 0:
                    step_size[name].append(float(np.abs(q[r + 1][groups[name]] - q[r][groups[name]]).max()))
            total.append(max(e.values()))
            vel_err.append(float(np.abs(env.data.qvel - v[r + 1]).max()))
            button_bad += int(not np.array_equal(env._cur_button_states, np.rint(b[r + 1]).astype(int)))
        print(f'REPLAY1 {label}: n {len(use)} | max abs qpos error {stats(total)} | qvel {stats(vel_err)} | button state mismatches {button_bad}/{len(use)}')
        for name in groups:
            print(f'REPLAY1 {label}:   {name:12s} {stats(errs[name])}')
        if shift == 0:
            for name in groups:
                print(f'REPLAY1 size of one recorded step: {name:12s} {stats(step_size[name])}')
            worst = int(np.argmax(total))
            print(f'REPLAY1 worst row {int(use[worst])} (step {int(use[worst] % 1001)}): ' + ', '.join(f'{k} {errs[k][worst]:.2e}' for k in groups))

    # 2. Restoring a state alone (no step) must give the recorded state back exactly (float32 storage).
    r = int(rows[0])
    env.set_state(q[r], v[r], b[r])
    print(f'REPLAY0 set_state round trip: qpos max abs diff {np.abs(env.data.qpos - q[r]).max():.1e} | button states {env._cur_button_states} recorded {b[r]}')

    # 3. Open loop over 19 and 79 recorded actions: random chunks and chunks in which the scene changes.
    for horizon in (19, 79):
        pool = sample_rows(cols, rng, 4000, horizon=horizon, margin=2)
        cube, drawer, window, button = change_flags(cols, lay, pool, horizon)
        active = pool[(cube > 0.06) | (drawer > 0.06) | (window > 0.06) | button]
        for label, chosen in (('random chunks', pool[:30]), ('chunks with a change', active[:30])):
            errs = {name: [] for name in groups}
            end_ok, any_ok, comp_fail, button_bad = 0, 0, {'cube': 0, 'button': 0, 'drawer': 0, 'window': 0}, 0
            for r in chosen:
                env.set_state(q[r], v[r], b[r])
                env.set_goal_state(q[r + horizon], b[r + horizon])
                seen = False
                for k in range(horizon):
                    info = env.step(a[r + k])[4]
                    seen = seen or bool(info['success'])
                e = qpos_errors(env, groups, q[r + horizon])
                for name in groups:
                    errs[name].append(e[name])
                s = env.goal_successes()
                end_ok += int(all(s.values()))
                any_ok += int(seen)
                for name in comp_fail:
                    comp_fail[name] += int(not s[name])
                button_bad += int(not np.array_equal(env._cur_button_states, np.rint(b[r + horizon]).astype(int)))
            n = len(chosen)
            print(f'REPLAY{horizon} {label}: n {n} | replay reaches the recorded state within the success tolerances: at the end {end_ok}/{n}, at any step {any_ok}/{n} | failed parts at the end {comp_fail} | button state mismatches {button_bad}/{n}')
            for name in groups:
                print(f'REPLAY{horizon} {label}:   {name:12s} {stats(errs[name])}')
    print('REPLAY_DONE')


def stage_success():
    cols = load_columns()
    q, v, b = cols['qpos'], cols['qvel'], cols['button_states']
    env = make_env()
    lay = env.qpos_layout
    rng = np.random.default_rng(1)

    # 1. Random (start, goal) pairs 19 steps apart.
    horizon = 19
    rows = sample_rows(cols, rng, 600, horizon=horizon)
    cube, drawer, window, button = change_flags(cols, lay, rows, horizon)
    start_ok, goal_ok = [], []
    comp = {'cube': [], 'button': [], 'drawer': [], 'window': []}
    for r in rows:
        env.set_state(q[r], v[r], b[r])
        env.set_goal_state(q[r + horizon], b[r + horizon])
        s0 = env.goal_successes()
        env.set_state(q[r + horizon], v[r + horizon], b[r + horizon])
        s1 = env.goal_successes()
        start_ok.append(all(s0.values()))
        goal_ok.append(all(s1.values()))
        for name in comp:
            comp[name].append(s0[name])
    start_ok, goal_ok = np.asarray(start_ok), np.asarray(goal_ok)
    comp = {k: np.asarray(x) for k, x in comp.items()}
    print(f'SUCCESS random pairs {horizon} steps apart: n {len(rows)} | goal state passes its own test {int(goal_ok.sum())}/{len(rows)} | start state already passes {int(start_ok.sum())}/{len(rows)} (these are not tasks)')
    # The environment's test against the rule recomputed from the recorded numbers.
    rule = {'cube': cube <= 0.04, 'drawer': drawer <= 0.04, 'window': window <= 0.04, 'button': ~button}
    for name in comp:
        print(f'SUCCESS part {name:6s}: passes at the start {int(comp[name].sum())}/{len(rows)} | agrees with the rule recomputed from qpos {int((comp[name] == rule[name]).sum())}/{len(rows)}')
    changed = (cube > 0.06) | (drawer > 0.06) | (window > 0.06) | button
    print(f'SUCCESS pairs with a change above the task thresholds: {int(changed.sum())}/{len(rows)}; of these the start passes {int(start_ok[changed].sum())} (must be 0)')
    print(f'SUCCESS share of random pairs with a change, by kind: cube {np.mean(cube > 0.06):.3f} drawer {np.mean(drawer > 0.06):.3f} window {np.mean(window > 0.06):.3f} button {np.mean(button):.3f}')

    # 2. The tolerance itself: move one coordinate of the state away from the goal.
    r = int(rows[0])
    base_q, base_v, base_b = q[r].astype(np.float64), v[r].astype(np.float64), np.rint(b[r]).astype(int)
    env.set_goal_state(base_q, base_b)
    env.set_state(base_q, base_v, base_b)
    print(f'SUCCESS tolerance test on row {r}: at the goal {env.goal_successes()}')
    for name, idx in (('cube x', lay['block_pos'].start), ('cube z', lay['block_pos'].start + 2), ('drawer', lay['drawer']), ('window', lay['window'])):
        line = []
        for delta in (0.039, 0.041, -0.039, -0.041):
            qq = base_q.copy()
            qq[idx] += delta
            env.set_state(qq, base_v, base_b)
            s = env.goal_successes()
            line.append(f'{delta:+.3f}: {"pass" if all(s.values()) else "fail " + "/".join(k for k, ok in s.items() if not ok)}')
        print(f'SUCCESS tolerance {name:7s} ' + ' | '.join(line))
    qq = base_q.copy()
    qq[lay['block_pos'].start] += 0.03
    qq[lay['block_pos'].start + 1] += 0.03
    env.set_state(qq, base_v, base_b)
    print(f'SUCCESS tolerance cube moved 0.03 in x and 0.03 in y (distance 0.042): {env.goal_successes()}')
    for i in range(2):
        bb = base_b.copy()
        bb[i] = 1 - bb[i]
        env.set_state(base_q, base_v, bb)
        print(f'SUCCESS button {i} flipped: {env.goal_successes()}')
    qq = base_q.copy()
    qq[lay['block_quat']] = [0.7071068, 0.0, 0.0, 0.7071068]
    env.set_state(qq, base_v, base_b)
    print(f'SUCCESS cube turned by 90 degrees about z (orientation is not tested): {env.goal_successes()}')
    print(f'SUCCESS targets held by the environment: block {env._data.mocap_pos[env._cube_target_mocap_ids[0]]} drawer {env._target_drawer_pos:.4f} window {env._target_window_pos:.4f} buttons {env._target_button_states}')
    print('SUCCESS_DONE')


def load_payload(path):
    import torch

    return torch.load(path, map_location='cpu', weights_only=False)


def describe_payload(tag, payload):
    print(f'{tag} keys {sorted(payload.keys())}')
    print(f'{tag} columns {payload["columns"]}')
    ep = payload['data'][0]
    print(f'{tag} one chunk: ' + ', '.join(f'{k} {tuple(x.shape)} {str(x.dtype).replace("torch.", "")}' for k, x in ep.items() if hasattr(x, 'shape')))
    print(f'{tag} tasks {len(payload["data"])} goal_offset_steps {payload.get("goal_offset_steps")} eval_budget {payload.get("eval_budget")} | episodes_idx[:8] {list(payload.get("episodes_idx", []))[:8]} start_steps[:8] {list(payload.get("start_steps", []))[:8]}')
    info = payload.get('task_info', {})
    print(f'{tag} task_info: ' + ', '.join(f'{k}={info[k]}' for k in ('dataset_name', 'sampling_mode', 'seed', 'num_episodes', 'candidate_count') if k in info))


def stage_cubefile():
    path = f'{REPO}/h_jepa/assets/eval_trajs/ogbench/goal_offset_20_pickup_val.pt'
    describe_payload('CUBEFILE', load_payload(path))


def stage_tasks(path):
    payload = load_payload(path)
    describe_payload('TASKFILE', payload)
    info = payload['task_info']
    print(f'TASKFILE {path}')
    for key in ('thresholds', 'counts_primary', 'counts_label', 'counts_combination', 'candidate_counts', 'rejected'):
        print(f'TASKFILE {key}: {info.get(key)}')
    cols = load_columns()
    env = make_env()
    groups = groups_of(env)
    primary = info['primary_kind']
    n = len(payload['data'])
    start_ok = end_ok = any_ok = same_rows = 0
    by_kind = {}
    errs = {name: [] for name in groups}
    first_success = []
    for i, ep in enumerate(payload['data']):
        q, v, b, a = (ep[k].numpy() for k in ('qpos', 'qvel', 'button_states', 'action'))
        row = int(cols['ep_offset'][payload['episodes_idx'][i]]) + int(payload['start_steps'][i])
        same_rows += int(np.array_equal(q, cols['qpos'][row:row + len(q)]) and np.array_equal(a, cols['action'][row:row + len(q)]) and int(ep['step_idx'][0]) == int(payload['start_steps'][i]))
        env.set_state(q[0], v[0], b[0])
        env.set_goal_state(q[-1], b[-1])
        start_ok += int(all(env.goal_successes().values()))
        seen = None
        for k in range(len(q) - 1):
            step_info = env.step(a[k])[4]
            if seen is None and bool(step_info['success']):
                seen = k + 1
        s = env.goal_successes()
        e = qpos_errors(env, groups, q[-1])
        for name in groups:
            errs[name].append(e[name])
        ok = all(s.values())
        end_ok += int(ok)
        any_ok += int(seen is not None)
        if seen is not None:
            first_success.append(seen)
        kind = by_kind.setdefault(primary[i], {'n': 0, 'end': 0, 'any': 0})
        kind['n'] += 1
        kind['end'] += int(ok)
        kind['any'] += int(seen is not None)
        if not ok:
            print(f'TASKFILE task {i} ({primary[i]}, labels {info["labels"][i]}): replay misses the goal at the end, parts {s}, errors ' + ', '.join(f'{k} {e[k]:.3f}' for k in ('cube_pos', 'drawer', 'window')))
    print(f'TASKFILE chunks equal to the dataset rows {same_rows}/{n} | start state already passes the goal test {start_ok}/{n} (must be 0)')
    print(f'TASKFILE open-loop replay of the {len(q) - 1} recorded actions: goal test passes at the end {end_ok}/{n}, at any step {any_ok}/{n} | by kind {by_kind}')
    if first_success:
        print(f'TASKFILE first step with success: median {np.median(first_success):.0f} min {min(first_success)} max {max(first_success)} (the goal row is step {len(q) - 1})')
    for name in groups:
        print(f'TASKFILE replay error at the goal row:   {name:12s} {stats(errs[name])}')
    print('TASKFILE_DONE')


class StubRenderer:
    def __init__(self, model, height=240, width=320, max_geom=10000, **kwargs):
        self._height, self._width = height, width

    def update_scene(self, data, camera=-1, scene_option=None):
        pass

    def enable_depth_rendering(self):
        pass

    def disable_depth_rendering(self):
        pass

    def enable_segmentation_rendering(self):
        pass

    def disable_segmentation_rendering(self):
        pass

    def render(self, *, out=None):
        return np.zeros((self._height, self._width, 3), dtype=np.uint8)

    def close(self):
        pass


def stage_world(path, mode, num_envs=None):
    """World.evaluate_from_dataset with the callables of scene_flat.yaml and policies that need no model."""
    import mujoco

    if mode == 'stub':
        mujoco.Renderer = StubRenderer
    import stable_worldmodel as swm
    from omegaconf import OmegaConf
    from stable_worldmodel.policy import BasePolicy

    class ReplayPolicy(BasePolicy):
        """Replays the recorded actions of each task, then holds still."""

        def __init__(self, actions):
            super().__init__()
            self.type = 'replay'
            self.actions = actions
            self.t = 0
            self.seen = []

        def reset(self):
            self.t = 0
            self.seen = []

        def get_action(self, info_dict, **kwargs):
            n, length, dim = self.actions.shape
            self.seen.append(np.asarray(info_dict['pixels'])[:, -1].copy())
            action = self.actions[:, self.t] if self.t < length - 1 else np.zeros((n, dim), dtype=np.float32)
            self.t += 1
            return action.astype(np.float32)

    payload = load_payload(path)
    cfg = OmegaConf.load(f'{REPO}/h_jepa/config/eval/scene_flat.yaml')
    n = int(num_envs or len(payload['data']))
    offset, budget = int(payload['goal_offset_steps']), int(payload['eval_budget'])
    cfg.world.max_episode_steps = 2 * budget
    world_cfg = OmegaConf.to_container(cfg.world, resolve=True)
    world_cfg['num_envs'] = n
    callables = OmegaConf.to_container(cfg.eval.callables, resolve=True)
    size = int(cfg.eval.img_size)
    print(f'WORLD {mode}: {path} | {n} environments, goal_offset_steps {offset}, eval_budget {budget}, image {size} | world {world_cfg}')
    print(f'WORLD callables {callables}')
    t0 = time.time()
    world = swm.World(**world_cfg, image_shape=(size, size), verbose=0)
    print(f'WORLD built in {time.time() - t0:.1f}s')
    primary = payload['task_info']['primary_kind'][:n]
    actions = np.stack([ep['action'].numpy() for ep in payload['data'][:n]])
    frames = np.stack([ep['pixels'].numpy() for ep in payload['data'][:n]]).transpose(0, 1, 3, 4, 2)  # (n, T, H, W, 3)

    def run(policy, label):
        world.set_policy(policy)
        chunk = {**payload, 'data': [dict(ep) for ep in payload['data'][:n]], 'episodes_idx': list(payload['episodes_idx'])[:n]}
        t0 = time.time()
        res = world.evaluate_from_dataset(None, episodes_idx=None, start_steps=None, goal_offset_steps=offset, eval_budget=budget, callables=callables, load_eval_trajs_path=chunk, process={})
        ok = np.asarray(res['episode_successes'], dtype=bool)
        kinds = {k: f'{int(ok[[p == k for p in primary]].sum())}/{primary.count(k)}' for k in sorted(set(primary))}
        steps = np.asarray(res['steps_to_success'], dtype=np.float64)
        first = f'median {np.nanmedian(steps):.0f} min {np.nanmin(steps):.0f} max {np.nanmax(steps):.0f}' if np.isfinite(steps).any() else 'none'
        print(f'WORLD {mode} {label}: success_rate {res["success_rate"]:.1f} ({int(ok.sum())}/{n}) | by kind {kinds} | steps to success {first} | {time.time() - t0:.1f}s')
        return res

    try:
        replay = ReplayPolicy(actions)
        run(replay, 'replay of the recorded actions')
        seen = np.stack(replay.seen, axis=1)  # (n, budget, H, W, 3): what the policy saw before each action
        print(f'WORLD pixels given to the policy: shape {seen.shape} dtype {seen.dtype} | info keys {len(world.infos)}')
        d0 = np.abs(seen[:, 0].astype(np.int16) - frames[:, 0]).mean()
        print(f'WORLD first observation vs the stored start frame: mean abs difference {d0:.3f} (the evaluator copies the stored frame, expect 0)')
        if mode == 'real':
            steps = min(offset, seen.shape[1])
            per_step = [float(np.abs(seen[:, t].astype(np.int16) - frames[:, t]).mean()) for t in range(1, steps)]
            print(f'WORLD rendered observation after t replayed actions vs stored frame t: mean abs difference per t {np.round(per_step, 2).tolist()}')
            print(f'WORLD RENDER_MAE_ALONG_REPLAY mean {np.mean(per_step):.3f} max {np.max(per_step):.3f} | for scale, stored frame t vs stored frame 0: {np.abs(frames[:, steps - 1].astype(np.int16) - frames[:, 0]).mean():.3f}')
        run(swm.policy.RandomPolicy(seed=0), 'random actions (control, expect about 0)')
    finally:
        world.close()
    print('WORLD_DONE')


# ----------------------------------------------------------------------------- GPU stages


def save_png(path, img):
    from PIL import Image

    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(path)


def sheet(rows):
    lines = []
    for r in rows:
        lines.append(np.concatenate([np.pad(x, ((1, 1), (1, 1), (0, 0)), constant_values=255) for x in r], axis=1))
    img = np.concatenate(lines, axis=0)
    return np.repeat(np.repeat(img, SCALE, axis=0), SCALE, axis=1)


def diff_image(a, b, gain=4):
    return np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)) * gain, 0, 255).astype(np.uint8)


def mae(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def stage_probe():
    import mujoco

    xml = '<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size=".3" rgba="1 0 0 1"/><camera name="c" pos="0 -2 0" xyaxes="1 0 0 0 0 1"/></worldbody></mujoco>'
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 64, 64)
    r.update_scene(d, camera='c')
    img = r.render()
    red = int(((img[..., 0] > 100) & (img[..., 1] < 80)).sum())
    print(f'EGL_PROBE_OK frame max {img.max()} red pixels {red}')


def stage_render(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cols = load_columns()
    q, v, b, a = cols['qpos'], cols['qvel'], cols['button_states'], cols['action']
    rng = np.random.default_rng(2)
    rows = sample_rows(cols, rng, 24, horizon=60, margin=2)
    # make sure all four button combinations are in the sample
    bi = np.rint(b).astype(int)
    for combo in ((0, 0), (0, 1), (1, 0), (1, 1)):
        hit = np.flatnonzero((bi[:, 0] == combo[0]) & (bi[:, 1] == combo[1]) & (np.arange(len(bi)) % 1001 < 900) & (np.arange(len(bi)) % 1001 > 2))
        if hit.size:
            rows = np.append(rows, hit[int(rng.integers(hit.size))])
    stored = load_frames(rows)
    later = load_frames(rows + 50)

    env = make_env()  # ob_type='states', pixel_look=True: the evaluator's setting
    t0 = time.time()
    rendered = np.stack([env.render_state(q[r], v[r], b[r]) for r in rows])
    per_call = (time.time() - t0) / len(rows) * 1000
    print(f'RENDER frame shape {rendered.shape[1:]} dtype {rendered.dtype} | {per_call:.1f} ms per render_state call')
    each = [mae(x, y) for x, y in zip(rendered, stored)]
    big = float((np.abs(rendered.astype(np.int16) - stored.astype(np.int16)).max(-1) > 16).mean())
    print(f'RENDER_MAE dataset look (states + pixel_look), render of the recorded state vs the stored frame: mean {np.mean(each):.3f} median {np.median(each):.3f} max {np.max(each):.3f} over {len(rows)} frames | share of pixels differing by more than 16: {big:.4f}')
    print(f'RENDER per frame {np.round(each, 2).tolist()}')
    print(f'RENDER per-channel mean: rendered {rendered.reshape(-1, 3).mean(0)} stored {stored.reshape(-1, 3).mean(0)}')
    print(f'RENDER for scale, stored frame vs the stored frame 50 steps later: mean {np.mean([mae(x, y) for x, y in zip(later, stored)]):.3f}')

    # Wrong settings, to show the comparison can tell them apart.
    flipped = np.stack([env.render_state(q[r], v[r], 1 - np.rint(b[r])) for r in rows])
    print(f'RENDER wrong button states (both flipped): mean {np.mean([mae(x, y) for x, y in zip(flipped, stored)]):.3f}')
    plain = make_env(pixel_look=False)
    opaque = np.stack([plain.render_state(q[r], v[r], b[r], camera='front_pixels') for r in rows])
    print(f'RENDER opaque arm (pixel_look=False, same camera): mean {np.mean([mae(x, y) for x, y in zip(opaque, stored)]):.3f}')
    front = np.stack([plain.render_state(q[r], v[r], b[r]) for r in rows])
    print(f'RENDER default states camera (front): mean {np.mean([mae(x, y) for x, y in zip(front, stored)]):.3f}')
    pix = make_env(ob_type='pixels')
    pix.set_state(q[rows[0]], v[rows[0]], b[rows[0]])
    ob = pix.compute_observation()
    print(f'RENDER ob_type=pixels observation vs states + pixel_look render of the same state: {mae(ob, rendered[0]):.3f} (expect 0) | observation shape {ob.shape}')

    # Render after a step, as the evaluator does: state t, recorded action t, against stored frame t+1.
    step_mae = []
    for r in rows[:16]:
        env.set_state(q[r], v[r], b[r])
        env.step(a[r])
        step_mae.append(mae(env.render(), load_frames([r + 1])[0]))
    print(f'RENDER_MAE after one replayed step vs stored frame t+1: mean {np.mean(step_mae):.3f} max {np.max(step_mae):.3f}')

    # The simulator state is put back after render_state.
    env.set_state(q[rows[0]], v[rows[0]], b[rows[0]])
    before = (env.data.qpos.copy(), env.data.qvel.copy(), env._cur_button_states.copy())
    env.render_state(q[rows[1]], v[rows[1]], b[rows[1]])
    same = np.array_equal(before[0], env.data.qpos) and np.array_equal(before[1], env.data.qvel) and np.array_equal(before[2], env._cur_button_states)
    print(f'RENDER render_state leaves qpos, qvel and button states unchanged: {same}')

    k = 8
    save_png(f'{out_dir}/render_vs_dataset.png', sheet([list(stored[:k]), list(rendered[:k]), [diff_image(x, y) for x, y in zip(rendered[:k], stored[:k])], list(opaque[:k])]))
    save_png(f'{out_dir}/render_vs_dataset_buttons.png', sheet([list(stored[-4:]), list(rendered[-4:]), [diff_image(x, y) for x, y in zip(rendered[-4:], stored[-4:])]]))
    print(f'RENDER saved {out_dir}/render_vs_dataset.png (rows: stored, rendered, |difference| x4, opaque arm) and render_vs_dataset_buttons.png (button states {bi[rows[-4:]].tolist()})')
    verdict = 'RENDER_MATCH' if np.mean(each) < 3.0 else 'RENDER_MISMATCH'
    print(f'{verdict} (mean abs pixel difference {np.mean(each):.3f}; threshold 3.0 of 255)')


def stage_taskrender(path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    payload = load_payload(path)
    info = payload['task_info']
    env = make_env()
    name = os.path.basename(path).replace('.pt', '')
    start_mae, goal_mae, picked, rows = [], [], [], []
    for kind in ('cube', 'drawer', 'window', 'button'):
        picked += [i for i, p in enumerate(info['primary_kind']) if p == kind][:2]
    picked = sorted(picked)
    for i in range(len(payload['data'])):
        ep = payload['data'][i]
        q, v, b = (ep[k].numpy() for k in ('qpos', 'qvel', 'button_states'))
        px = ep['pixels'].numpy().transpose(0, 2, 3, 1)
        env.set_state(q[0], v[0], b[0])
        env.set_goal_state(q[-1], b[-1])
        start = env.render().copy()
        goal = env.render_goal()
        start_mae.append(mae(start, px[0]))
        goal_mae.append(mae(goal, px[-1]))
        if i in picked:
            rows.append([px[0], start, px[-1], goal, diff_image(px[-1], px[0])])
    print(f'TASKRENDER {name}: {len(start_mae)} tasks | rendered start vs stored start frame: mean {np.mean(start_mae):.3f} max {np.max(start_mae):.3f} | render_goal vs stored goal frame: mean {np.mean(goal_mae):.3f} max {np.max(goal_mae):.3f}')
    save_png(f'{out_dir}/{name}_tasks.png', sheet(rows))
    print(f'TASKRENDER saved {out_dir}/{name}_tasks.png (columns: stored start, rendered start, stored goal, render_goal, |goal - start| x4; tasks {picked} kinds {[info["primary_kind"][i] for i in picked]})')


if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'h5':
        attempt('h5', stage_h5)
    elif stage == 'env':
        attempt('env', stage_env)
    elif stage == 'replay':
        attempt('replay', stage_replay)
    elif stage == 'success':
        attempt('success', stage_success)
    elif stage == 'cubefile':
        attempt('cubefile', stage_cubefile)
    elif stage == 'tasks':
        attempt('tasks', lambda: stage_tasks(sys.argv[2]))
    elif stage == 'world':
        attempt('world', lambda: stage_world(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None))
    elif stage == 'probe':
        attempt('probe', stage_probe)
    elif stage == 'render':
        attempt('render', lambda: stage_render(sys.argv[2]))
    elif stage == 'taskrender':
        attempt('taskrender', lambda: stage_taskrender(sys.argv[2], sys.argv[3]))
    else:
        raise SystemExit(__doc__)
