"""CPU test of the full AntSoccer recording path with a STUB renderer.

CPU nodes have no GL libraries, so mujoco.Renderer is replaced by a class that returns black
frames. Everything else is the real code path: collect_antsoccer.py -> swm.World ->
MegaWrapper -> AntSoccerEnv(ob_type='pixels') -> AntSoccerExplorePolicy -> HDF5.
The frames in the resulting file are black, so the file is deleted after the checks.

usage: as_cpu_pipeline.py <config-name> <output-dir>
"""
import os
import runpy
import sys

import numpy as np
import mujoco


class StubRenderer:
    def __init__(self, model, height=240, width=320, max_geom=10000, **kwargs):
        self._height, self._width = height, width

    def update_scene(self, data, camera=-1, scene_option=None):
        pass

    def render(self, *, out=None):
        return np.zeros((self._height, self._width, 3), dtype=np.uint8)

    def close(self):
        pass


mujoco.Renderer = StubRenderer

cfg, out = sys.argv[1], sys.argv[2]
script = '/scratch/js16012/H-JEPA_official/scripts/data/collect_antsoccer.py'
sys.argv = [script, '--config-name', cfg, f'cache_dir={out}', f'hydra.run.dir={out}/hydra_{cfg}']
runpy.run_path(script, run_name='__main__')

import h5py
import hdf5plugin  # noqa: F401

path = f'{out}/{cfg}.h5'
np.set_printoptions(precision=2, suppress=True, linewidth=200)
with h5py.File(path, 'r') as f:
    print('H5', path)
    print({k: (f[k].shape, str(f[k].dtype)) for k in f.keys()})
    off, ln = f['ep_offset'][:], f['ep_len'][:]
    print('ep_len', ln, 'ep_offset', off)
    ok = True
    for e, (o, l) in enumerate(zip(off, ln)):
        s = slice(o, o + l)
        act, phase, direction = f['action'][s], f['phase'][s], f['direction'][s]
        ball, xy, mode = f['ball_xy'][s], f['xy'][s], f['soccer_mode'][s]
        aligned = (
            np.isfinite(act[:-1]).all() and np.isnan(act[-1]).all()
            and np.isfinite(phase[:-1]).all() and np.isnan(phase[-1])
            and np.isfinite(direction[:-1]).all() and np.isnan(direction[-1]).all()
        )
        ok &= bool(aligned)
        print(f'episode {e}: rows {l} mode {int(mode[0])} step_idx {f["step_idx"][o]}..{f["step_idx"][o + l - 1]} '
              f'| action/phase/direction finite on rows 0..{l - 2} and NaN on the last row: {bool(aligned)} '
              f'| ball path {np.linalg.norm(np.diff(ball, axis=0), axis=1).sum():.2f} net {np.linalg.norm(ball[-1] - ball[0]):.2f} '
              f'| ant path {np.linalg.norm(np.diff(xy, axis=0), axis=1).sum():.2f} | ball-expert share {np.nanmean(phase):.2f} '
              f'| success rows {int((f["success"][s] > 0).sum())}')
    px = f['pixels'][:8]
    print('pixels', f['pixels'].shape, f['pixels'].dtype, 'max value in first rows (stub renderer, expect 0):', int(px.max()))
    print('goal', f['goal'].shape, f['goal'].dtype, '| qpos', f['qpos'].shape, '| qvel', f['qvel'].shape, '| proprio', f['proprio'].shape)
    print('PIPELINE_OK' if ok else 'PIPELINE_ALIGNMENT_PROBLEM', cfg)
os.remove(path)
print('removed', path, '(black frames from the stub renderer)')
