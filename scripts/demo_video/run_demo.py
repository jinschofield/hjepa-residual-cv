"""Dec 9: one AntMaze evaluation task for the Thursday demo video. Runs the normal evaluation (eval.py, same config and seeds)
with two read-only hooks: (1) every environment step, the small numeric entries of the info dict of env 0 (true state: qpos etc.);
(2) at every planning call, ALL of the top level's imagined waypoints (the stock waypoint log keeps only the first and the last).
Nothing the model sees or does is changed. Usage: run_demo.py <steplog.pt> <hydra overrides...>"""
import os, sys, atexit
import numpy as np, torch
HJ = "/scratch/js16012/H-JEPA_official/h_jepa"
sys.path.insert(0, HJ); sys.path.insert(0, os.path.dirname(HJ)); os.chdir(HJ)
OUT = sys.argv.pop(1)
import stable_worldmodel.world as W
STEPS = []
_orig_step = W.World.step
def _step(self):
    _orig_step(self)
    rec = {}
    for k, v in (self.infos or {}).items():
        if 'pixel' in k: continue
        try: a = np.asarray(v)
        except Exception: continue
        if a.dtype.kind not in 'fiub' or a.size == 0: continue
        a0 = a[0] if a.ndim >= 1 and a.shape[0] == self.num_envs else a
        if np.size(a0) <= 512: rec[k] = np.array(a0, dtype=np.float32)
    rec['terminated'] = float(np.asarray(self.terminateds)[0]); rec['truncated'] = float(np.asarray(self.truncateds)[0])
    rec['chunk_start'] = float(int(os.environ.get('HJEPA_WPLOG_CHUNK', 'tasks_-01')[6:9]))   # which evaluation task this step belongs to (sweep runs)
    STEPS.append(rec)
W.World.step = _step
def _save():
    os.makedirs(os.path.dirname(OUT), exist_ok=True); torch.save(STEPS, OUT); print(f"steplog: {len(STEPS)} steps -> {OUT}", flush=True)
atexit.register(_save)
import importlib
_mods = []
for _mn in ("hierarchical_solver", "h_jepa.hierarchical_solver"):
    try: _mods.append(importlib.import_module(_mn))
    except Exception as _e: print(f"no module {_mn}: {_e!r}", flush=True)
for HS in _mods:
  for name in dir(HS):
    C = getattr(HS, name)
    if isinstance(C, type) and '_wplog_add' in C.__dict__ and not getattr(C._wplog_add, '_demo', False):
        _orig_add = C._wplog_add
        def _add(self, info_dict, obs_e, goal_e, wp_top, *a, __o=_orig_add, **k):
            __o(self, info_dict, obs_e, goal_e, wp_top, *a, **k)
            if wp_top is not None and getattr(self, '_wplog', None):
                lat = wp_top[0][:, 0] if wp_top[0].ndim == 4 else wp_top[0]
                self._wplog[-1]['wall'] = lat.detach().float().cpu().clone()
        _add._demo = True; C._wplog_add = _add; print(f"hooked {HS.__name__}.{name}._wplog_add", flush=True)
import runpy
sys.argv[0] = os.path.join(HJ, 'eval.py')
runpy.run_path(os.path.join(HJ, 'eval.py'), run_name='__main__')
