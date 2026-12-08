import json,numpy as np
from scipy.stats import spearmanr
D='/scratch/js16012/hjepa_home/results/diag/ambition_l2'; out={}
for env,p in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    rows=[json.loads(l) for l in open(f'{D}/{p}l2o_fixed2_fd2_p42.jsonl')]
    pts=[]; last=None; ep=-1
    for r in rows:
        if r['steps_taken']==0 and r['call_idx']==0: ep+=1; last=None
        if last is not None and r.get('realised_prev_subgoal_dist') is not None and last['subgoal_from_obs']>0:
            pts.append((last['l2_actions']['nn_dist_over_queue_nn'], r['realised_prev_subgoal_dist']/last['subgoal_from_obs'], ep)); last=None
        if 'l2_actions' in r and r.get('subgoal_from_obs') is not None: last=r
    P=np.array(pts) if pts else np.zeros((0,3)); out[env]=P[:,:2].round(3).tolist()
    if len(P)<5: print(env,'pairs',len(P)); continue
    x,y=P[:,0],P[:,1]
    print(f"{env:9s} plans {len(rows)} pairs {len(P)} episodes {ep+1}  S median {np.median(x):.1f} (thirds {np.median(np.sort(x)[:len(x)//3]):.0f}/{np.median(np.sort(x)[-len(x)//3:]):.0f})  share left median: raw {np.median(y):.2f} squared {np.median(y**2):.2f}  rho {spearmanr(x,y)[0]:+.2f}  R2 raw {np.corrcoef(x,y)[0,1]**2:.3f}  R2 log-log {np.corrcoef(np.log(x),np.log(np.clip(y,1e-4,None)))[0,1]**2:.3f}  R2 (S, y^2) {np.corrcoef(x,y**2)[0,1]**2:.3f}  y range {y.min():.2f}-{np.percentile(y,95):.2f}-{y.max():.2f} x range {x.min():.1f}-{x.max():.1f}")
json.dump(out,open('/scratch/js16012/tmp/bypass/stray_r2.json','w'))
