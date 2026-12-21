import sys,numpy as np
sys.argv=['x']; src=open('rescue_len2.py').read().split('print("Tasks are flagged')[0]; exec(src)
print("Flag: PLAIN model (training seed 42), median share of the waypoint distance left when the next plan is made (u) above the env median. Planner seed 42.")
for env,pre in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    P=load(f'{pre}l2o_fixed2_fd2')
    if not P: print(env,'no plain log'); continue
    u=np.array([e['u'] for e in P]); ok=~np.isnan(u); thr=np.nanmedian(u); fl=ok&(u>thr); un=ok&(u<=thr)
    print(f"== {env}: u median {thr:.2f}, quartiles {np.nanpercentile(u,25):.2f}/{np.nanpercentile(u,75):.2f}; flagged {fl.sum()}, unflagged {un.sum()}, no u {int((~ok).sum())}")
    R=load(f'{pre}l2o_fact_fixed2_resid_fd2')
    if R:
        ur=np.array([e['u'] for e in R]); print(f"   residual model u on flagged tasks {np.nanmean(ur[fl]):.2f} (plain {np.nanmean(u[fl]):.2f}); on unflagged {np.nanmean(ur[un]):.2f} (plain {np.nanmean(u[un]):.2f})")
    base=None
    for lab,m,tags in [('plain, other seeds','l2o_fixed2',['_ts43','_ts44']),('residual only','l2o_fact_fixed2_resid',['','_ts43','_ts44']),('length loss only','l2o_rand_uni',['','_ts43','_ts44']),('all three','l2o_fact_uni_resid',['','_ts43','_ts44'])]:
        V=[x for x in (per_task(pre+m+t, env) for t in tags) if x is not None]
        if not V: print(f"   {lab:22s} no per-task results"); continue
        v=np.mean(V,0); a,b=100*v[fl].mean(),100*v[un].mean()
        if base is None: base=(a,b)
        print(f"   {lab:22s} n={len(V)} | flagged {a:5.1f} ({a-base[0]:+5.1f}) | unflagged {b:5.1f} ({b-base[1]:+5.1f})")
