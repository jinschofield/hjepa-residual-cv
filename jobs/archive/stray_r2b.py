import json,numpy as np
from scipy.stats import spearmanr
D='/scratch/js16012/hjepa_home/results/diag/ambition_l2'; out={}
K=['nn_dist_over_queue_nn','sat_frac','dist_to_mean_over_std','z_norm']
for env,p in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    rows=[json.loads(l) for l in open(f'{D}/{p}l2o_fixed2_fd2_p42.jsonl')]
    pts=[]; last=None; ep=-1
    for r in rows:
        if r['steps_taken']==0 and r['call_idx']==0: ep+=1; last=None
        if last is not None and r.get('realised_prev_subgoal_dist') is not None and last['subgoal_from_obs']>0:
            pts.append([last['l2_actions'][k] for k in K]+[r['realised_prev_subgoal_dist']/last['subgoal_from_obs'], ep]); last=None
        if 'l2_actions' in r and r.get('subgoal_from_obs') is not None: last=r
    P=np.array(pts); y=np.log(np.clip(P[:,4],3e-3,30)); print(f"== {env} plans {len(P)}  sat_frac median {np.median(P[:,1]):.2f} range {P[:,1].min():.2f}-{P[:,1].max():.2f}; dist_to_mean/std median {np.median(P[:,2]):.2f}")
    for i,k in enumerate(K):
        x=P[:,i]; print(f"   per plan    {k:24s} rho {spearmanr(x,P[:,4])[0]:+.2f}  R2(log y) {np.corrcoef(x,y)[0,1]**2:.3f}")
    eps=np.unique(P[:,5]); E=np.array([[np.mean(P[P[:,5]==e,i]) for i in range(4)]+[np.median(P[P[:,5]==e,4]), np.mean(P[P[:,5]==e,0]>np.median(P[:,0]))] for e in eps])
    if len(eps)>5:
        for i,k in enumerate(K+['_','share of plans above median S']):
            if k=='_': continue
            x=E[:,i]; print(f"   per episode {k:30s} rho {spearmanr(x,E[:,4])[0]:+.2f}  R2 {np.corrcoef(x,np.log(np.clip(E[:,4],3e-3,30)))[0,1]**2:.3f}  (n {len(eps)})")
    out[env]={'plan_sat':P[:,[1,4]].round(3).tolist(),'ep':E[:,[0,1,4]].round(3).tolist()}
json.dump(out,open('/scratch/js16012/tmp/bypass/stray_r2b.json','w'))
