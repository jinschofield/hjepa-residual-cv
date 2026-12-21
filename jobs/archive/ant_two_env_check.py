"""Dec 5: does a SECOND AntMaze environment in one process still render correctly under OSMesa? (planning_eval builds a new World per chunk.)"""
import os, numpy as np, h5py, hdf5plugin, yaml, gc
from PIL import Image
import gymnasium as gym, stable_worldmodel as swm  # noqa
H=os.environ['HJEPA_HOME']; C='/scratch/js16012/H-JEPA_official/h_jepa/config/eval'
c=yaml.safe_load(open(f'{C}/ant_flat.yaml')); w={k:v for k,v in c['world'].items() if k not in ('env_name','num_envs','max_episode_steps','history_size','frame_skip')}
with h5py.File(f"{H}/{c['eval']['dataset_name']}.h5",'r') as f:
    off=f['ep_offset'][:]; idx=[int(off[e])+t for e,t in [(0,5),(3,40),(7,60)]]; rec={k:[f[k][i] for i in idx] for k in ('pixels','qpos','qvel')}
def check(tag, env):
    env.reset(seed=0); u=env.unwrapped; d=[]
    for j in range(3):
        u.set_state(qpos=rec['qpos'][j], qvel=rec['qvel'][j]); img=None
        for g in (lambda: u.env.get_ob(), lambda: u.get_ob(), lambda: u.render(), lambda: env.render()):
            try:
                x=g()
                if x is not None and np.asarray(x).ndim==3: img=np.asarray(x); break
            except Exception: pass
        if img.shape!=rec['pixels'][j].shape: img=np.asarray(Image.fromarray(img).resize(rec['pixels'][j].shape[1::-1]))
        d.append(float(np.abs(img.astype(int)-rec['pixels'][j].astype(int)).mean()))
    print(f"TWOENV {tag}: mean abs diff to recorded frames {np.mean(d):.2f} {[round(x,2) for x in d]}", flush=True)
e1=gym.make(c['world']['env_name'], **w); check('first env', e1)
e2=gym.make(c['world']['env_name'], **w); check('second env, first still open', e2)
check('first env again', e1)
e1.close(); e2.close(); del e1, e2; gc.collect()
e3=gym.make(c['world']['env_name'], **w); check('third env, after closing the others', e3)
# as the evaluation does: swm.World per chunk
for k in range(2):
    W=swm.World(**{**c['world'], 'num_envs':1}, image_shape=(224,224)); W.reset(seed=0) if hasattr(W,'reset') else None
    u=W.envs.envs[0].unwrapped if hasattr(W,'envs') and hasattr(W.envs,'envs') else None
    print('World', k, 'built; inner env', type(u).__name__ if u is not None else 'not reachable', flush=True)
    if u is not None:
        d=[]
        for j in range(3):
            u.set_state(qpos=rec['qpos'][j], qvel=rec['qvel'][j]); x=None
            for g in (lambda: u.env.get_ob(), lambda: u.get_ob(), lambda: u.render()):
                try:
                    x=g()
                    if x is not None and np.asarray(x).ndim==3: x=np.asarray(x); break
                except Exception: x=None
            if x is not None:
                if x.shape!=rec['pixels'][j].shape: x=np.asarray(Image.fromarray(x).resize(rec['pixels'][j].shape[1::-1]))
                d.append(float(np.abs(x.astype(int)-rec['pixels'][j].astype(int)).mean()))
        print(f"TWOENV World {k}: mean abs diff {np.mean(d) if d else float('nan'):.2f} {[round(x,2) for x in d]}", flush=True)
    try: W.close()
    except Exception as ex: print('close', ex)
