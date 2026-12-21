# Nov 29: are the evaluation tasks off the training data?  Position moves per top-level segment (10 env steps) and straightness, training data vs evaluation trajectories.
import h5py, numpy as np, torch, sys
H='/scratch/js16012/hjepa_home'; R='/scratch/js16012/H-JEPA_official/h_jepa'
def stats(P, seg=10, n=4):   # list of (T, d) position arrays -> per-segment move, straightness over n segments
    mv=[]; st=[]
    for p in P:
        q=p[::seg]
        if len(q)<2: continue
        d=np.linalg.norm(q[1:]-q[:-1],axis=1); mv.append(d)
        for i in range(0,len(q)-n): 
            L=d[i:i+n].sum()
            if L>1e-6: st.append(np.linalg.norm(q[i+n]-q[i])/L)
    return np.concatenate(mv), np.array(st)
def h5eps(path, key, maxeps=3000, cols=None):
    f=h5py.File(path,'r'); print('  keys', path.split('/')[-1], list(f.keys())[:30]); off=f['ep_offset'][:]; ln=f['ep_len'][:]; idx=np.random.default_rng(0).choice(len(off), min(maxeps,len(off)), replace=False)
    out=[]
    for i in sorted(idx):
        x=f[key][off[i]:off[i]+ln[i]]; out.append(x[:,cols] if cols is not None else x)
    return out
def rep(name, tr, ev):
    mt,st=stats(tr); me,se=stats(ev); q=np.quantile
    print(f"{name}: move per segment  train median {np.median(mt):.3f} [p10 {q(mt,.1):.3f}, p90 {q(mt,.9):.3f}]   eval median {np.median(me):.3f} [p10 {q(me,.1):.3f}, p90 {q(me,.9):.3f}]   share of eval moves above the train p90: {np.mean(me>q(mt,.9)):.2f}")
    print(f"{name}: straightness over 4 segments (1 = straight)  train median {np.median(st):.2f} [p10 {q(st,.1):.2f}, p90 {q(st,.9):.2f}]   eval median {np.median(se):.2f}   share of eval windows straighter than the train p90: {np.mean(se>q(st,.9)):.2f}", flush=True)
def ev(path, key, cols=None):
    d=torch.load(path, map_location='cpu', weights_only=False); out=[]
    for t in d['data']:
        x=np.asarray(t[key], dtype=np.float32); out.append(x[:,cols] if cols is not None else x)
    return out
for name, tr, trk, trc, evp, evk, evc in [
    ('AntMaze (xy)', f'{H}/visual_antmaze_medium_explore_stitch_train.h5','xy',None, f'{R}/assets/eval_trajs/ant/expert_grid_d3_n50.pt','xy',None),
    ('AntMaze val file (xy)', f'{H}/visual_antmaze_medium_explore_stitch_train.h5','xy',None, None,None,None),
    ('FourRoom (xy)', f'{H}/fourroom_tp35_d1.h5','xy',None, f'{R}/assets/eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt','xy',None),
    ('Push-T (agent xy)', f'{H}/pusht_expert_train.h5','state',[0,1], f'{R}/assets/eval_trajs/pusht/goal_offset_75_val.pt','state',[0,1]),
    ('Push-T (block xy)', f'{H}/pusht_expert_train.h5','state',[2,3], f'{R}/assets/eval_trajs/pusht/goal_offset_75_val.pt','state',[2,3]),
    ('Cube (effector pos)', f'{H}/cube_single_expert_train.h5','proprio_effector_pos',None, f'{R}/assets/eval_trajs/ogbench/goal_offset_20_pickup_val.pt','proprio_effector_pos',None)]:
    try:
        T=h5eps(tr,trk,cols=trc)
        E=ev(evp,evk,evc) if evp else h5eps(f'{H}/visual_antmaze_medium_stitch_val.h5','xy')
        rep(name,T,E)
    except Exception as e: print(name,'ERR',repr(e)[:300], flush=True)
