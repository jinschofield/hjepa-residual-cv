"""CPU logic test for the AntSoccer wrapper and collection policy (ob_type='states', no rendering).

Sections print their own PASS/FAIL line so that one failure does not hide the others.
"""
import os
import sys
import time
import traceback
from collections import defaultdict
from functools import partial

import numpy as np
import gymnasium as gym

import stable_worldmodel as swm  # noqa: F401  (registers swm/OGBAntSoccer-v0)
from stable_worldmodel.wrapper import EverythingToInfoWrapper, SyncWorld, VariationWrapper
from stable_worldmodel.envs.ogbench import AntSoccerExplorePolicy

HOME = os.environ['HJEPA_HOME']
np.set_printoptions(precision=2, suppress=True, linewidth=200)
RESULTS = {}


def make_env(max_steps, **kw):
    env = gym.make('swm/OGBAntSoccer-v0', max_episode_steps=max_steps, ob_type='states', terminate_at_goal=False, **kw)
    return EverythingToInfoWrapper(env)


def describe(v):
    a = np.asarray(v)
    return f'{type(v).__name__}{a.shape}:{a.dtype}'


def section(name):
    def deco(fn):
        print(f'\n===== {name} =====', flush=True)
        t0 = time.time()
        try:
            fn()
            RESULTS[name] = 'PASS'
        except Exception:
            traceback.print_exc()
            RESULTS[name] = 'FAIL'
        print(f'[{RESULTS[name]}] {name} ({time.time() - t0:.1f}s)', flush=True)
        return fn
    return deco


@section('A. construct, reset, step, info keys')
def _a():
    env = make_env(50, maze_type='arena', dataset_type='navigate')
    base = env.unwrapped
    model0 = base.model
    obs, info = env.reset(seed=0)
    print('state ob', np.asarray(obs).shape, 'nq', base.model.nq, 'nv', base.model.nv, 'action space', env.action_space)
    print('maze_type', base._maze_type, 'free cells', len(base.all_cells), 'goal_tol', base._goal_tol, 'class', type(base).__name__)
    print('model recompiled at reset:', base.model is not model0)
    obs2, r, te, tr, info2 = env.step(env.action_space.sample())
    for k in sorted(info):
        print(f'  reset {k:16s} {describe(info[k]):28s} step {describe(info2[k]) if k in info2 else "MISSING"}')
    assert set(info) == set(info2), (set(info) ^ set(info2))
    for k in info:
        a, b = np.asarray(info[k]), np.asarray(info2[k])
        assert a.shape == b.shape, (k, a.shape, b.shape)
    assert np.asarray(info['qpos']).shape == (22,) and np.asarray(info['qvel']).shape == (20,) and np.asarray(info['proprio']).shape == (29,)
    assert np.allclose(info['xy'], info['qpos'][:2]) and np.allclose(info['ball_xy'], info['qpos'][-7:-5])
    print('agent xy', info['xy'], 'ball xy', info['ball_xy'], 'goal xy', info['goal_xy'], 'ball_goal_dist', info['ball_goal_dist'])
    print('init_ij', info['init_ij'], 'ball_init_ij', info['ball_init_ij'], 'goal_ij', info['goal_ij'], 'soccer_mode', info['soccer_mode'])

    # success is defined on the ball: put the ball on the goal with the ant far away.
    goal = np.asarray(base.cur_goal_xy, dtype=float)
    base.set_agent_ball_xy(goal + np.array([3.0, 0.0]), goal)
    print('compute_success with ball on goal and ant 3 units away:', base.compute_success())
    assert base.compute_success()
    base.set_agent_ball_xy(goal, goal + np.array([0.6, 0.0]))
    print('compute_success with ant on goal and ball 0.6 away:', base.compute_success())
    assert not base.compute_success()

    # set_navigation_goal moves the goal and returns a goal observation.
    wrapper = env
    while not hasattr(wrapper, 'set_navigation_goal'):
        wrapper = wrapper.env
    wrapper.set_navigation_goal(goal_ij=wrapper.sample_goal_ij())
    print('after set_navigation_goal: goal xy', np.asarray(base.cur_goal_xy), 'target geom pos', base.model.geom('target').pos)
    assert np.all(np.isfinite(base.model.geom('target').pos))

    # default OGBench evaluation task (no dataset_type).
    env2 = make_env(50, maze_type='arena')
    _, i2 = env2.reset(seed=1, options={'task_id': 4})
    print('task_id=4:', 'init_ij', i2['init_ij'], 'ball_init_ij', i2['ball_init_ij'], 'goal_ij', i2['goal_ij'], 'mode', i2['soccer_mode'])
    assert tuple(i2['init_ij']) == (6, 6) and tuple(i2['ball_init_ij']) == (1, 1) and tuple(i2['goal_ij']) == (6, 1)


@section('B. task sampling (200 resets per type)')
def _b():
    for dtype in ['navigate', 'stitch']:
        env = make_env(50, maze_type='arena', dataset_type=dtype)
        modes, d_ab, same_cell, distinct = [], [], 0, 0
        for s in range(200):
            _, info = env.reset(seed=1000 + s)
            modes.append(int(info['soccer_mode']))
            d_ab.append(np.linalg.norm(info['xy'] - info['ball_xy']))
            a, b, g = tuple(info['init_ij']), tuple(info['ball_init_ij']), tuple(info['goal_ij'])
            same_cell += a == b
            distinct += len({a, b, g}) == 3
        modes, d_ab = np.array(modes), np.array(d_ab)
        print(f'{dtype}: modes {dict(zip(*np.unique(modes, return_counts=True)))}; agent/ball same cell {same_cell}/200; three distinct cells {distinct}/200')
        for m in np.unique(modes):
            x = d_ab[modes == m]
            print(f'   mode {m}: initial agent-ball distance min {x.min():.2f} mean {x.mean():.2f} max {x.max():.2f}')
        _, i1 = env.reset(seed=77)
        _, i2 = env.reset(seed=77)
        print('   same seed gives same cells:', tuple(i1['init_ij']) == tuple(i2['init_ij']) and tuple(i1['goal_ij']) == tuple(i2['goal_ij']),
              '| same xy (OGBench cell noise uses the unseeded global numpy rng):', np.allclose(i1['xy'], i2['xy']))


@section('C. camera geometry: where the ball centre projects in the 64x64 back view')
def _c():
    env = make_env(50, maze_type='arena', dataset_type='navigate')
    env.reset(seed=0)
    base = env.unwrapped
    wrapper = env
    while not hasattr(wrapper, 'ball_pixel_coords'):
        wrapper = wrapper.env
    centre = np.array([10.0, 10.0])
    for off in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (0, 2), (0, -2), (3, 0)]:
        base.set_agent_ball_xy(centre, centre + np.array(off, dtype=float))
        uv, vis = wrapper.ball_pixel_coords()
        print(f'  ball at ant + {off}: pixel (u,v) = {uv}, in frame {vis}')
    lim = {}
    for name, vec in [('+x', (1, 0)), ('-x', (-1, 0)), ('+y', (0, 1)), ('-y', (0, -1))]:
        last = 0.0
        for d in np.arange(0, 8, 0.05):
            base.set_agent_ball_xy(centre, centre + d * np.array(vec, dtype=float))
            if wrapper.ball_pixel_coords()[1]:
                last = d
            else:
                break
        lim[name] = last
    print('  ball centre stays in frame up to these distances from the ant:', {k: round(float(v), 2) for k, v in lim.items()})
    base.set_agent_ball_xy(centre, centre + np.array([1.0, 0.0]))
    u1 = wrapper.ball_pixel_coords()[0]
    base.set_agent_ball_xy(centre, centre)
    u0 = wrapper.ball_pixel_coords()[0]
    print(f'  scale: {abs(u1[0] - u0[0]):.1f} px per unit, so the ball (radius 0.25) is about {2 * 0.25 * abs(u1[0] - u0[0]):.1f} px wide')


KEYS = ['xy', 'ball_xy', 'goal_xy', 'success', 'phase', 'soccer_mode', 'ball_in_view', 'ball_goal_dist', 'action', 'qpos', 'direction']


def rollout(dataset_type, maze_type, max_steps, n_episodes, num_envs=2, seed=0, actor='expert', verbose=True):
    env_fns = [partial(make_env, max_steps, maze_type=maze_type, dataset_type=dataset_type) for _ in range(num_envs)]
    envs = VariationWrapper(SyncWorld(env_fns))
    envs.unwrapped.autoreset_mode = gym.vector.AutoresetMode.DISABLED
    policy = AntSoccerExplorePolicy(
        dataset_type=dataset_type,
        loco_restore_path=f'{HOME}/ogbench_experts/ant',
        ball_restore_path=f'{HOME}/ogbench_experts/antball',
        seed=0,
    )
    t0 = time.time()
    policy.set_env(envs)
    policy.set_seed(0)
    t_load = time.time() - t0
    rng = np.random.default_rng(seed)
    policy.reset()
    _, infos = envs.reset(seed=seed)
    bufs = [defaultdict(list) for _ in range(num_envs)]

    def dump(i):
        for k in KEYS:
            bufs[i][k].append(np.array(infos[k][i]).copy())

    for i in range(num_envs):
        dump(i)
    episodes, n_done, n_steps, t_act, t_env = [], 0, 0, 0.0, 0.0
    first_action_time = None
    while n_done < n_episodes:
        t = time.time()
        if actor == 'expert':
            actions = policy.get_action(infos)
        else:
            actions = rng.uniform(-1, 1, envs.action_space.shape).astype(np.float32)
        dt = time.time() - t
        if first_action_time is None:
            first_action_time = dt
        else:
            t_act += dt
        assert np.all(np.isfinite(actions)) and np.abs(actions).max() <= 1.0
        t = time.time()
        _, _, term, trunc, infos = envs.step(actions)
        t_env += time.time() - t
        n_steps += num_envs
        for i in range(num_envs):
            dump(i)
        for i in range(num_envs):
            if term[i] or trunc[i]:
                b = {k: np.array(v) for k, v in bufs[i].items()}
                bufs[i].clear()
                assert np.all(np.isfinite(b['qpos'])), 'NaN in qpos'
                ball, xy, goal0 = b['ball_xy'], b['xy'], b['goal_xy'][0]
                phase = b['phase'][1:]
                ep = dict(
                    mode=int(b['soccer_mode'][0]),
                    rows=len(xy),
                    ball_net=float(np.linalg.norm(ball[-1] - ball[0])),
                    ball_path=float(np.linalg.norm(np.diff(ball, axis=0), axis=1).sum()),
                    ant_net=float(np.linalg.norm(xy[-1] - xy[0])),
                    ant_path=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                    d0_ball_goal=float(np.linalg.norm(ball[0] - goal0)),
                    min_ball_goal=float(b['ball_goal_dist'].min()),
                    d0_ant_goal=float(np.linalg.norm(xy[0] - goal0)),
                    min_ant_goal=float(np.linalg.norm(xy - b['goal_xy'], axis=1).min()),
                    success_steps=int((b['success'] > 0).sum()),
                    goal_changes=int((np.abs(np.diff(b['goal_xy'], axis=0)).sum(axis=1) > 0).sum()),
                    ball_phase=float((phase == 1).mean()),
                    in_view=float(b['ball_in_view'].mean()),
                    ant_z_min=float(b['qpos'][:, 2].min()),
                )
                episodes.append(ep)
                n_done += 1
                if verbose:
                    print('  ep', n_done, ' '.join(f'{k}={v:.2f}' if isinstance(v, float) else f'{k}={v}' for k, v in ep.items()), flush=True)
                if n_done >= n_episodes:
                    break
                envs.unwrapped._autoreset_envs = np.zeros(num_envs)
                _, info_i = envs.envs[i].reset(seed=seed + num_envs + n_done)
                for k, v in info_i.items():
                    if k in infos:
                        infos[k][i] = v
                policy.reset_env(i)
                dump(i)
    per_step_act = 1e3 * t_act / max(n_steps / num_envs - 1, 1) / num_envs
    per_step_env = 1e3 * t_env / n_steps
    print(f'  -> {actor} {maze_type} {dataset_type}: {len(episodes)} episodes, {n_steps} env steps; expert load {t_load:.1f}s, first action call {first_action_time:.1f}s, '
          f'then {per_step_act:.2f} ms/step policy + {per_step_env:.2f} ms/step simulator (no rendering); '
          f'goal resamples {policy.num_goal_resamples}, stuck virtual goals {policy.num_virtual_goals}')
    for m in sorted({e['mode'] for e in episodes}):
        es = [e for e in episodes if e['mode'] == m]
        print(f'  -> mode {m}: n={len(es)} | ball path mean {np.mean([e["ball_path"] for e in es]):.2f} (min {np.min([e["ball_path"] for e in es]):.2f}) '
              f'| ball net {np.mean([e["ball_net"] for e in es]):.2f} | ant path {np.mean([e["ant_path"] for e in es]):.2f} '
              f'| episodes with success {sum(e["success_steps"] > 0 for e in es)}/{len(es)} | goal changes {np.mean([e["goal_changes"] for e in es]):.2f} '
              f'| ball-expert share {np.mean([e["ball_phase"] for e in es]):.2f} | ball centre in frame {np.mean([e["in_view"] for e in es]):.2f}')
    envs.close()
    return episodes


@section('D. arena stitch, expert, 16 episodes x 201 steps')
def _d():
    eps = rollout('stitch', 'arena', 201, 16)
    drib = [e for e in eps if e['mode'] == 1]
    nav = [e for e in eps if e['mode'] == 0]
    assert drib and nav, 'expected both stitch modes in 16 episodes'
    assert np.mean([e['ball_path'] for e in drib]) > 2.0, 'ball barely moves under the ball expert'
    assert np.mean([e['d0_ant_goal'] - e['min_ant_goal'] for e in nav]) > 2.0, 'ant does not approach the goal under the locomotion expert'


@section('E. arena stitch, RANDOM actions (baseline), 8 episodes x 201 steps')
def _e():
    rollout('stitch', 'arena', 201, 8, actor='random', verbose=False)


@section('F. arena navigate, expert, 4 episodes x 201 steps (what the GPU smoke test records)')
def _f():
    rollout('navigate', 'arena', 201, 4)


@section('G. arena navigate, expert, 6 episodes x 1001 steps (full-length episodes)')
def _g():
    eps = rollout('navigate', 'arena', 1001, 6)
    assert np.mean([e['ball_path'] for e in eps]) > 5.0, 'ball barely moves in navigate episodes'


@section('H. medium maze (oracle subgoals): stitch 6 x 501 and navigate 2 x 1001')
def _h():
    rollout('stitch', 'medium', 501, 6)
    rollout('navigate', 'medium', 1001, 2)


print('\n===== SUMMARY =====')
for k, v in RESULTS.items():
    print(f'{v}  {k}')
sys.exit(0 if all(v == 'PASS' for v in RESULTS.values()) else 1)
