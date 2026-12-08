"""Checks for the AntSoccer GPU smoke test (needs a node that can render).

usage:
  as_smoke_inspect.py probe                 render one trivial frame (is EGL usable?)
  as_smoke_inspect.py dataset <file.h5>     keys, shapes, ball movement, sample frames, ball visibility
  as_smoke_inspect.py extras <out_dir>      time per step, goal image variants, goal marker, top view
"""
import os
import sys
import time
import traceback

import numpy as np

np.set_printoptions(precision=2, suppress=True, linewidth=200)
SCALE = 4  # contact sheets are enlarged with nearest-neighbour


def attempt(name, fn):
    print(f'--- {name}', flush=True)
    try:
        fn()
    except Exception:
        traceback.print_exc()
        print(f'CHECK_FAIL {name}', flush=True)


def save_png(path, img):
    from PIL import Image

    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(path)


def sheet(rows):
    """rows: list of lists of HxWx3 frames -> one enlarged image."""
    lines = []
    width = max(len(r) for r in rows)
    for r in rows:
        r = list(r) + [np.zeros_like(r[0])] * (width - len(r))
        lines.append(np.concatenate([np.pad(x, ((1, 1), (1, 1), (0, 0)), constant_values=255) for x in r], axis=1))
    img = np.concatenate(lines, axis=0)
    return np.repeat(np.repeat(img, SCALE, axis=0), SCALE, axis=1)


def segmentation(base, camera='back'):
    """(rgb, ball pixel count, ant pixel count) for the current simulator state."""
    import mujoco

    r = base.custom_renderer
    r.update_scene(base.data, camera=camera)
    rgb = r.render().copy()
    r.enable_segmentation_rendering()
    seg = r.render().copy()
    r.disable_segmentation_rendering()
    is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    ball_id = base.model.geom('ball').id
    torso = base.model.body('torso').id
    ant_geoms = [g for g in range(base.model.ngeom) if base.model.body_rootid[base.model.geom_bodyid[g]] == torso]
    ball_px = int((is_geom & (seg[..., 0] == ball_id)).sum())
    ant_px = int((is_geom & np.isin(seg[..., 0], ant_geoms)).sum())
    return rgb, ball_px, ant_px


def probe():
    import mujoco

    m = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size=".3" rgba="1 0 0 1"/>'
        '<camera name="c" pos="0 -2 0.5" xyaxes="1 0 0 0 0 1"/></worldbody></mujoco>'
    )
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 64, 64)
    r.update_scene(d, camera='c')
    f = r.render()
    print('EGL_PROBE_OK frame max', int(f.max()), 'red pixels', int((f[..., 0] > 150).sum()))


def dataset(path):
    import h5py
    import hdf5plugin  # noqa: F401

    out_dir = os.path.dirname(path)
    tag = os.path.basename(path).replace('.h5', '')
    f = h5py.File(path, 'r')
    print('H5_KEYS', {k: (f[k].shape, str(f[k].dtype)) for k in f.keys()})
    off, ln = f['ep_offset'][:], f['ep_len'][:]
    n = int(ln.sum())
    print('episodes', len(ln), 'ep_len', ln, 'total rows', n)

    def timing():
        txt = path.replace('.h5', '.txt')
        elapsed = [float(l.split(':')[1]) for l in open(txt) if l.startswith('elapsed_seconds')][0]
        rt = f['render_time'][:]
        print(f'TIME whole collect script {elapsed:.1f}s for {n} recorded rows = {1e3 * elapsed / n:.1f} ms per row '
              f'(includes start-up, expert loading and JIT); render call mean {1e3 * rt.mean():.2f} ms, max {1e3 * rt.max():.2f} ms')

    attempt('time per step (whole script)', timing)

    def movement():
        for e, (o, l) in enumerate(zip(off, ln)):
            s = slice(o, o + l)
            ball, xy, phase = f['ball_xy'][s], f['xy'][s], f['phase'][s]
            print(f'BALL episode {e}: mode {int(f["soccer_mode"][o])} rows {l} | ball path {np.linalg.norm(np.diff(ball, axis=0), axis=1).sum():.2f} '
                  f'net {np.linalg.norm(ball[-1] - ball[0]):.2f} | ant path {np.linalg.norm(np.diff(xy, axis=0), axis=1).sum():.2f} '
                  f'| ball-goal distance {f["ball_goal_dist"][o]:.2f} -> min {f["ball_goal_dist"][s].min():.2f} | success rows {int((f["success"][s] > 0).sum())} '
                  f'| ball-expert share {np.nanmean(phase):.2f} | ball centre in frame (geometry) {f["ball_in_view"][s].mean():.2f} '
                  f'| last action NaN {bool(np.isnan(f["action"][o + l - 1]).all())}')

    attempt('ball movement per episode (modes: 0 walk only, 1 dribble only, 2 walk to ball then dribble)', movement)

    px = f['pixels'][:]
    goal = f['goal'][:]

    def pixel_stats():
        d = np.abs(np.diff(px.astype(np.int16), axis=0)).mean(axis=(1, 2, 3))
        print(f'PIXELS shape {px.shape} dtype {px.dtype} min {px.min()} max {px.max()} mean per channel {px.mean(axis=(0, 1, 2))} '
              f'std {px.std():.1f} | mean abs change between consecutive rows {d.mean():.2f} | distinct frames {len({x.tobytes() for x in px})}/{len(px)}')
        print(f'GOAL shape {goal.shape} dtype {goal.dtype} mean per channel {goal.mean(axis=(0, 1, 2))} distinct {len({x.tobytes() for x in goal})}')
        assert px.max() > 0 and px.std() > 1, 'frames look empty'

    attempt('pixel statistics', pixel_stats)

    def frames():
        picks = []
        for e, (o, l) in enumerate(zip(off, ln)):
            vis = np.flatnonzero(f['ball_in_view'][o:o + l] > 0)
            d = np.linalg.norm(f['ball_xy'][o:o + l] - f['xy'][o:o + l], axis=1)
            t = int(vis[np.argmin(np.abs(d[vis] - 1.2))]) if len(vis) else int(l // 2)
            picks.append((e, t))
        for k, (e, t) in enumerate(picks[:4]):
            p = f'{out_dir}/{tag}_frame{k}_ep{e}_t{t}.png'
            save_png(p, px[off[e] + t])
            save_png(f'{out_dir}/{tag}_goal_ep{e}.png', goal[off[e] + t])
            print(f'FRAME saved {p} (mode {int(f["soccer_mode"][off[e]])}, ant-ball distance {np.linalg.norm(f["ball_xy"][off[e] + t] - f["xy"][off[e] + t]):.2f}, '
                  f'ball centre in frame {bool(f["ball_in_view"][off[e] + t])}, ball pixel {f["ball_px"][off[e] + t]})')
        strip = [[px[off[e] + t] for t in np.linspace(0, ln[e] - 1, 8).astype(int)] for e in range(min(4, len(ln)))]
        save_png(f'{out_dir}/{tag}_sheet.png', sheet(strip + [[goal[off[e]] for e in range(min(4, len(ln)))]]))
        print(f'SHEET saved {out_dir}/{tag}_sheet.png (one row per episode, 8 evenly spaced frames; last row = goal image of each episode; enlarged x{SCALE})')

    attempt('sample frames', frames)

    def visibility():
        from stable_worldmodel.envs.ogbench.antsoccer_env import AntSoccerEnv

        env = AntSoccerEnv(maze_type='arena', ob_type='pixels', width=64, height=64, terminate_at_goal=False)
        env.reset(seed=0)
        base = env.env
        rows = np.arange(0, n, 3)
        ball_px, ant_px, diff = [], [], []
        for i in rows:
            base.set_state(f['qpos'][i], f['qvel'][i])
            rgb, b, a = segmentation(base)
            ball_px.append(b)
            ant_px.append(a)
            diff.append(np.abs(rgb.astype(np.int16) - px[i].astype(np.int16)).mean())
        ball_px, ant_px, diff = np.array(ball_px), np.array(ant_px), np.array(diff)
        geo = f['ball_in_view'][:][rows] > 0
        dist = np.linalg.norm(f['ball_xy'][:][rows] - f['xy'][:][rows], axis=1)
        print(f'BALL_VISIBLE (segmentation render of {len(rows)} recorded states): ball has >=1 pixel in {np.mean(ball_px >= 1):.2f} of frames, >=6 pixels in {np.mean(ball_px >= 6):.2f}; '
              f'ball pixels when visible: mean {ball_px[ball_px > 0].mean() if (ball_px > 0).any() else 0:.1f} max {ball_px.max()} of 4096; ant pixels mean {ant_px.mean():.0f}')
        print(f'BALL_VISIBLE geometry flag ball_in_view agrees with segmentation (>=1 px) in {np.mean(geo == (ball_px >= 1)):.2f} of frames; '
              f'in frame by geometry but hidden: {int((geo & (ball_px == 0)).sum())}; visible but centre outside frame: {int((~geo & (ball_px > 0)).sum())}')
        for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 5), (5, 99)]:
            m = (dist >= lo) & (dist < hi)
            if m.any():
                print(f'   ant-ball distance {lo}-{hi}: {int(m.sum())} frames, ball visible in {np.mean(ball_px[m] >= 1):.2f}, mean ball pixels {ball_px[m].mean():.1f}')
        print(f'RERENDER recorded pixels vs re-render from recorded qpos/qvel: mean abs difference {diff.mean():.2f} (0-255 scale), max {diff.max():.2f}')

    attempt('ball visibility in the rendered frames', visibility)


def extras(out_dir):
    import mujoco
    from stable_worldmodel.envs.ogbench.antsoccer_env import AntSoccerEnv

    def goal_images():
        env = AntSoccerEnv(maze_type='arena', ob_type='pixels', width=64, height=64, terminate_at_goal=False)
        env.reset(seed=3, options={'task_id': 1})
        base = env.env
        goal_xy = np.asarray(base.cur_goal_xy, dtype=float)
        imgs = []
        for name, offset in [('upstream_placement', (0.0, 0.0)), ('agent_offset_0_-1', (0.0, -1.0)), ('agent_offset_1_0', (1.0, 0.0))]:
            qpos, qvel = base.data.qpos.copy(), base.data.qvel.copy()
            base.set_agent_ball_xy(goal_xy + np.array(offset), goal_xy)
            rgb, b, a = segmentation(base)
            base.set_state(qpos, qvel)
            save_png(f'{out_dir}/goal_{name}.png', rgb)
            imgs.append(rgb)
            print(f'GOAL_IMAGE {name}: ant placed at goal + {offset}, ball on the goal -> ball pixels {b}, ant pixels {a}; saved {out_dir}/goal_{name}.png')
        # Does the picture change when only the goal location changes? (floor colour encodes position)
        a_img = env._render_goal_observation()
        env.set_navigation_goal(goal_ij=(1, 1))
        b_img = env._render_goal_observation()
        env.set_navigation_goal(goal_ij=(6, 6))
        c_img = env._render_goal_observation()
        print(f'GOAL_IMAGE location encoding: mean abs difference between goal images at cells (1,1) and (6,6): {np.abs(b_img.astype(int) - c_img.astype(int)).mean():.1f}; '
              f'floor colour at image corner {b_img[2, 2]} vs {c_img[2, 2]}')
        save_png(f'{out_dir}/goal_variants_sheet.png', sheet([imgs, [a_img, b_img, c_img]]))

    attempt('goal image variants', goal_images)

    def marker():
        env = AntSoccerEnv(maze_type='arena', ob_type='pixels', width=64, height=64, terminate_at_goal=False, show_goal_marker=True)
        env.reset(seed=3, options={'task_id': 1})
        base = env.env
        goal_xy = np.asarray(base.cur_goal_xy, dtype=float)
        base.set_agent_ball_xy(goal_xy + np.array([1.0, -1.0]), goal_xy + np.array([-0.8, 0.6]))
        img = base.get_ob()
        red = int(((img[..., 0] > 170) & (img[..., 1] < 110) & (img[..., 2] < 130)).sum())
        save_png(f'{out_dir}/goal_marker_demo.png', img)
        print(f'GOAL_MARKER show_goal_marker=True: red pixels {red}; saved {out_dir}/goal_marker_demo.png')

    attempt('optional goal marker', marker)

    def topdown():
        env = AntSoccerEnv(maze_type='arena', ob_type='pixels', width=256, height=256, camera_name=None, terminate_at_goal=False)
        _, info = env.reset(seed=3, options={'task_id': 1})
        img = env.env.get_ob()
        save_png(f'{out_dir}/topdown_256.png', img)
        print(f'TOPDOWN whole-arena view at 256x256 saved {out_dir}/topdown_256.png (ant {info["xy"]}, ball {info["ball_xy"]}, goal {info["goal_xy"]}); '
              f'at 64x64 this view gives about {64 / 30:.1f} px per unit, i.e. a ball about 1 px wide')

    attempt('top view (context only)', topdown)

    def step_time():
        import stable_worldmodel as swm
        from stable_worldmodel.envs.ogbench import AntSoccerExplorePolicy

        num_envs = 2
        world = swm.World('swm/OGBAntSoccer-v0', num_envs=num_envs, image_shape=(64, 64), max_episode_steps=100000, verbose=0,
                          maze_type='arena', dataset_type='navigate', ob_type='pixels', width=64, height=64, camera_name='back', terminate_at_goal=False)
        world.set_policy(AntSoccerExplorePolicy(dataset_type='navigate', seed=0))
        world.reset(seed=0)
        for _ in range(10):
            world.step()
        t0 = time.time()
        iters = 150
        for _ in range(iters):
            world.step()
        dt = time.time() - t0
        ms = 1e3 * dt / (iters * num_envs)
        print(f'STEP_TIME steady state, {num_envs} envs in one process, policy + simulator + two 64x64 renders, no disk writes: {ms:.2f} ms per environment step '
              f'({1e3 * dt / iters:.2f} ms per vector step)')
        for name, eps, steps in [('arena navigate train', 1000, 1001), ('arena navigate val', 100, 1001), ('arena stitch train', 5000, 201), ('arena stitch val', 500, 201)]:
            print(f'   estimate for {name}: {eps} x {steps} steps = {eps * steps * ms / 3.6e6:.1f} hours in one process at this rate')

    attempt('time per step (steady state)', step_time)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'probe':
        probe()
    elif mode == 'dataset':
        dataset(sys.argv[2])
    elif mode == 'extras':
        extras(sys.argv[2])
