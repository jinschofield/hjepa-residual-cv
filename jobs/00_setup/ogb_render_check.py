"""Dec 4: do our OGBench environments reproduce the recorded frames? For each environment: build it as the evaluation config does, set recorded states,
render, compare with the recorded frame (0-255 mean abs difference; two recorded frames 20 steps apart give the scale). Saves side-by-side PNGs."""
import os, sys, numpy as np, h5py, hdf5plugin, yaml, inspect, traceback
from PIL import Image
import gymnasium as gym, stable_worldmodel as swm  # noqa
H=os.environ['HJEPA_HOME']; O='/scratch/js16012/tmp/render_check'; os.makedirs(O, exist_ok=True); C='/scratch/js16012/H-JEPA_official/h_jepa/config/eval'
for name,cfg in [('scene','scene_flat'),('cube','cube_flat'),('ant','ant_flat'),('humanoid','humanoid_flat')]:
    try:
        c=yaml.safe_load(open(f'{C}/{cfg}.yaml')); w={k:v for k,v in c['world'].items() if k not in ('env_name','num_envs','max_episode_steps','history_size','frame_skip')}
        ds=c['eval']['dataset_name']
        with h5py.File(f'{H}/{ds}.h5','r') as f:
            keys=list(f.keys()); off=f['ep_offset'][:]; idx=[int(off[e])+t for e,t in [(0,5),(3,40),(7,60)]]
            rec={k:[f[k][i] for i in idx] for k in ('pixels','qpos','qvel','button_states') if k in f}; later=[f['pixels'][i+20] for i in idx]
        print(f'== {name}: dataset {ds} keys {keys[:25]}', flush=True)
        env=gym.make(c['world']['env_name'], **w); env.reset(seed=0); u=env.unwrapped; outs=[]
        for j in range(len(idx)):
            kw={'qpos':rec['qpos'][j],'qvel':rec['qvel'][j]}
            if 'button_states' in rec and 'button_states' in inspect.signature(u.set_state).parameters: kw['button_states']=rec['button_states'][j]
            u.set_state(**kw)
            img=None
            for getter in (lambda: u.render(), lambda: env.render(), lambda: u.get_ob() if hasattr(u,'get_ob') else None, lambda: u.env.get_ob()):
                try:
                    x=getter()
                    if x is not None and np.asarray(x).ndim==3: img=np.asarray(x); break
                except Exception: pass
            if img is None: raise RuntimeError('no image from the environment')
            if img.shape!=rec['pixels'][j].shape: img=np.asarray(Image.fromarray(img).resize(rec['pixels'][j].shape[1::-1]))
            outs.append(img)
        d=[np.abs(a.astype(int)-b.astype(int)) for a,b in zip(outs,rec['pixels'])]; s=[np.abs(a.astype(int)-b.astype(int)).mean() for a,b in zip(later,rec['pixels'])]
        print(f'{name}: RENDER vs recorded mean abs diff {np.mean([x.mean() for x in d]):.2f} (per state {[round(float(x.mean()),2) for x in d]}) | share of pixels off by >20: {np.mean([(x.max(-1)>20).mean() for x in d]):.3f} | recorded frames 20 steps apart: {np.mean(s):.2f}', flush=True)
        Image.fromarray(np.concatenate([np.concatenate([a,b,np.clip(np.abs(a.astype(int)-b.astype(int))*4,0,255).astype(np.uint8)],1) for a,b in zip(outs,rec['pixels'])],0)).save(f'{O}/{name}.png'); env.close()
    except Exception:
        print(f'{name}: CHECK_FAIL', flush=True); traceback.print_exc()
