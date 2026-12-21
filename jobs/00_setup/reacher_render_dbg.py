"""Dec 4: why does the ported Reacher render differ from the recorded frames? Render the same recorded state several ways, compare, save PNGs."""
import numpy as np, h5py, hdf5plugin, os
from PIL import Image
O='/scratch/js16012/tmp/reacher_dbg'; os.makedirs(O, exist_ok=True)
with h5py.File('/scratch/js16012/hjepa_home/reacher_val.h5','r') as f:
    idx=[10,35,300]; px=[f['pixels'][i] for i in idx]; qp=[f['qpos'][i] for i in idx]; qv=[f['qvel'][i] for i in idx]; tp=[f['target_pos'][i] for i in idx]
def rep(name, imgs):
    d=[np.abs(a.astype(int)-b.astype(int)) for a,b in zip(imgs,px)]
    print(f"{name:42s} mean abs diff {np.mean([x.mean() for x in d]):6.2f} | per channel {np.mean([x.mean((0,1)) for x in d],0).round(1)} | share of pixels off by >20: {np.mean([(x.max(-1)>20).mean() for x in d]):.3f}", flush=True)
    Image.fromarray(np.concatenate([np.concatenate([a,b,np.clip(np.abs(a.astype(int)-b.astype(int))*4,0,255).astype(np.uint8)],1) for a,b in zip(imgs,px)],0)).save(f"{O}/{name.replace(' ','_')}.png")
from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
def run(name, env, cam=None, prep=None):
    out=[]
    for q,v in zip(qp,qv):
        env.set_state(q,v); 
        if prep: prep(env)
        out.append(env.render(224,224,cam) if cam is not None else env.render(224,224))
    rep(name,out)
env=ReacherDMControlWrapper(task='qpos_match', seed=0); env.reset(seed=0); run('A wrapper reset seed0', env)
print('target geom pos after reset', env.env.physics.named.data.geom_xpos['target',:2], 'recorded target_pos', tp[0], 'model ncam', env.env.physics.model.ncam)
for c in range(env.env.physics.model.ncam): run(f'A camera {c}', env, cam=c) if c>0 else None
env2=ReacherDMControlWrapper(task='hard', seed=0); env2.reset(seed=0); run('B wrapper task hard', env2)
env3=ReacherDMControlWrapper(task='qpos_match', seed=0); env3.reset(seed=0, options={'variation':['rendering.render_target']}); run('C variation render_target sampled', env3)
from dm_control import suite
raw=suite.load('reacher','hard', task_kwargs={'random':0}); raw.reset()
class R:
    def __init__(s,e): s.e=e
    def set_state(s,q,v): s.e.physics.data.qpos[:]=q; s.e.physics.data.qvel[:]=v; s.e.physics.forward()
    def render(s,h,w,cam=0): return s.e.physics.render(h,w,cam)
r=R(raw); run('D raw dm_control reacher hard', r)
def hide(e): e.e.physics.named.model.geom_rgba['target',3]=0
run('E raw dm_control, target hidden', r, prep=hide)
def move(e): 
    hide(e)
r2=R(suite.load('reacher','easy', task_kwargs={'random':0})); r2.e.reset(); run('F raw dm_control reacher easy, hidden', r2, prep=hide)
try:
    import stable_worldmodel as swm
    w=swm.World('swm/ReacherDMControl-v0', num_envs=1, image_shape=(224,224), max_episode_steps=100, verbose=0, task='qpos_match'); w.reset(seed=0)
    print('World info keys', sorted(w.infos.keys())[:30])
    u=w.envs.envs[0].unwrapped; out=[]
    for q,v in zip(qp,qv):
        u.set_state(q,v); out.append(np.asarray(w.envs.envs[0].render()) if hasattr(w.envs.envs[0],'render') else u.render(224,224))
    print('World render shape', out[0].shape); rep('G through swm.World wrappers', [o if o.shape==(224,224,3) else np.asarray(Image.fromarray(o).resize((224,224))) for o in out])
    p=np.asarray(w.infos['pixels'])[0]; p=p[-1] if p.ndim==4 else p; print('World pixels', p.shape, p.dtype, 'vs direct render of the same state:', float(np.abs(p.astype(int)-u.render(224,224).astype(int)).mean()))
except Exception as e:
    import traceback; traceback.print_exc()
