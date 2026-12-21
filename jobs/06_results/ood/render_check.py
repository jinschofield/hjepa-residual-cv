# Does a CPU (OSMesa) render of a recorded AntMaze state match the frame stored in the existing GPU-rendered task file?
import sys, numpy as np, torch
sys.path.insert(0,'/scratch/js16012/H-JEPA_official/h_jepa'); sys.path.insert(0,'/scratch/js16012/H-JEPA_official/h_jepa/scripts')
from planning_eval import load_eval_config
import generate_maze_expert_grid_eval_tasks as G
cfg=load_eval_config(config_name='ant_flat', config_path=None)
d=torch.load('assets/eval_trajs/ant/expert_grid_d3_n50.pt', map_location='cpu', weights_only=False)
print('d3 file keys', [k for k in d if k!='data'], '| task keys', {k:(tuple(v.shape) if hasattr(v,'shape') else type(v).__name__) for k,v in d['data'][0].items()})
env=G._build_locomaze_env(cfg); env.reset(seed=0)
diffs=[]
for ti in (0,7,23,41):
    t=d['data'][ti]
    for key_q,key_v,key_p,idx in (('goal_qpos','goal_qvel','goal',0),('qpos','qvel','pixels',0),('qpos','qvel','pixels',-1)):
        if key_q not in t or key_p not in t: continue
        q=np.asarray(t[key_q][idx],dtype=np.float64); v=np.asarray(t[key_v][idx],dtype=np.float64)
        env.env.set_state(q,v); ob=np.asarray(env.env.get_ob())
        rec=np.asarray(t[key_p][idx])
        if rec.ndim==3 and rec.shape[0] in (1,3,4): rec=rec.transpose(1,2,0)
        if rec.shape!=ob.shape: print('shape mismatch',key_p,rec.shape,ob.shape); continue
        df=np.abs(rec.astype(np.int32)-ob.astype(np.int32)); diffs.append(df.mean()); print(f'task {ti} {key_p}[{idx}] shape {ob.shape}: mean abs pixel diff {df.mean():.2f}, p99 {np.quantile(df,.99):.0f}, max {df.max()} (0-255 scale)')
print('RENDER_CHECK mean abs diff over frames %.2f, worst frame %.2f'%(np.mean(diffs),np.max(diffs)) if diffs else 'RENDER_CHECK no comparable frames')
