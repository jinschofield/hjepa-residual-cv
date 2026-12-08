"""Dec 4: why is the HumanoidMaze pixel observation black in the render check? Also: are the goal images in the evaluation task file (made on a GPU node) black?"""
import os, numpy as np, h5py, hdf5plugin, yaml, torch, traceback
from PIL import Image
import gymnasium as gym, stable_worldmodel as swm  # noqa
H=os.environ['HJEPA_HOME']; O='/scratch/js16012/tmp/render_check'; C='/scratch/js16012/H-JEPA_official/h_jepa/config/eval'
st=lambda x: f"shape {np.asarray(x).shape} mean {np.asarray(x).mean():.1f} max {np.asarray(x).max()}"
for name in ('humanoid','ant'):
    c=yaml.safe_load(open(f'{C}/{name}_flat.yaml')); w={k:v for k,v in c['world'].items() if k not in ('env_name','num_envs','max_episode_steps','history_size','frame_skip')}
    env=gym.make(c['world']['env_name'], **w); ob,info=env.reset(seed=0); u=env.unwrapped; b=getattr(u,'env',u); print(' types', type(env).__name__, type(u).__name__, type(b).__name__)
    print(f"== {name}: world kwargs {w}"); print(" obs from reset:", st(ob), "| get_ob after reset:", st(b.get_ob()), "| camera", getattr(b,'custom_camera',None), "| qpos z", float(b.data.qpos[2]), flush=True)
    Image.fromarray(np.asarray(b.get_ob())).save(f'{O}/{name}_after_reset.png')
    with h5py.File(f"{H}/{c['eval']['dataset_name']}.h5",'r') as f: q=f['qpos'][45]; v=f['qvel'][45]; px=f['pixels'][45]
    u.set_state(qpos=q, qvel=v); img=np.asarray(b.get_ob()); print(' ob_type', getattr(b,'_ob_type',None), '| render()', st(b.render()), '| torso z', float(b.data.qpos[2]), '| model cams', b.model.ncam, '| renderer size', getattr(b,'width',None), getattr(b,'height',None))
    print(" after set_state: qpos applied", bool(np.allclose(b.data.qpos, q, atol=1e-4)), "| get_ob", st(img), "| recorded", st(px), "| diff", float(np.abs(img.astype(int)-px.astype(int)).mean()), "| nan in sim", bool(np.isnan(b.data.qpos).any() or np.isnan(b.data.xpos).any()), flush=True)
    Image.fromarray(np.concatenate([img,px],1)).save(f'{O}/{name}_set_state.png')
    try:
        import mujoco
        b.data.qpos[:]=q; b.data.qvel[:]=v; mujoco.mj_forward(b.model,b.data); img2=np.asarray(b.render()); print(" direct qpos write + mj_forward + render:", st(img2), "| diff", float(np.abs(img2.astype(int)-px.astype(int)).mean()), flush=True)
        Image.fromarray(np.concatenate([img2,px],1)).save(f'{O}/{name}_direct.png')
    except Exception: traceback.print_exc()
    p=os.path.join('/scratch/js16012/hjepa_home/eval_trajs', name); fs=sorted(os.listdir(p))[:3]
    for fn in fs:
        try:
            d=torch.load(os.path.join(p,fn), weights_only=False, map_location='cpu'); eps=d['data'] if isinstance(d,dict) and 'data' in d else d
            e=eps[0]; ks=list(e.keys()) if isinstance(e,dict) else type(e); print(f" task file {fn}: top keys {list(d.keys())[:8] if isinstance(d,dict) else type(d)} | episode keys {ks}")
            for k in ('goal','pixels','goal_pixels'):
                if isinstance(e,dict) and k in e: a=np.asarray(e[k]); print(f"   {k}: {st(a)}"); a2=a.reshape(-1,*a.shape[-3:])[-1]; Image.fromarray(a2.astype(np.uint8) if a2.shape[-1]==3 else np.moveaxis(a2,0,-1).astype(np.uint8)).save(f'{O}/{name}_task_{k}.png')
        except Exception: traceback.print_exc()
    env.close()
