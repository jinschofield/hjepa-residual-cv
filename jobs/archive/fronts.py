# Nov 29: "in distribution on several necessary fronts".  Per model: violations on each front; does the WORST front predict success better than any single one?
import json,glob,re,os,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'; A=json.load(open(f'{H}/results/diag/anchor.json'))
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def loo(S,X):
    X1=np.column_stack([np.ones(len(S)),X]); p=np.zeros(len(S))
    for i in range(len(S)):
        m=np.arange(len(S))!=i; b,*_=np.linalg.lstsq(X1[m],S[m],rcond=None); p[i]=X1[i]@b
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
z=lambda v:(v-v.mean())/(v.std() or 1)
for env in ['ant','fourroom','pusht','cube']:
    W={}; F={}; T={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    for f in glob.glob(f'{H}/results/diag/wpfar_{env}_s*.json'): F.update(json.load(open(f)))
    for f in glob.glob(f'{H}/results/diag/wptail_{env}_s*.json'): T.update(json.load(open(f)))
    rows=[]
    for a,r in W.items():
        s=succ(env,a); an=A.get(f'{env}/{a}')
        if s is None or s<15 or an is None or a not in F: continue
        route=r['m4']['search']['wall_off_true']['median']; state=r['m2']['search']['w1_offstates']['median']/max(r['real_state_offstates'],1e-6)
        far=T[a]['far']['way_xy'] if (env=='ant' and a in T) else F[a]['far']['Wn']
        rows.append((s,route,far,an['disp_x4_median'],state,r['m2']['search']['w1_size']['median']))
    M=np.array(rows); 
    if len(M)<10: print(env,'too few',len(M)); continue
    S=M[:,0]; names=['route (W, all trips)','route on far trips','action (O)','state (looks real)']; Z=np.column_stack([z(M[:,i]) for i in (1,2,3,4)])
    print(f"== {env}: {len(M)} models.  rho / R2 / unseen R2")
    for i,n in enumerate(names): print(f"   {n:24s} {spearmanr(Z[:,i],S)[0]:+.2f} / {np.corrcoef(Z[:,i],S)[0,1]**2:.2f} / {loo(S,Z[:,i:i+1]):+.2f}")
    for n,v in [('worst front (max of 4)',Z.max(1)),('mean of 4 fronts',Z.mean(1)),('worst of route, far, action',Z[:,:3].max(1)),('mean of route, far, action',Z[:,:3].mean(1))]:
        print(f"   {n:28s} {spearmanr(v,S)[0]:+.2f} / {np.corrcoef(v,S)[0,1]**2:.2f} / {loo(S,v[:,None]):+.2f}")
    print(f"   all 4 fronts fitted          R2 {1-((S-np.column_stack([np.ones(len(S)),Z])@np.linalg.lstsq(np.column_stack([np.ones(len(S)),Z]),S,rcond=None)[0])**2).sum()/((S-S.mean())**2).sum():.2f} / unseen {loo(S,Z):+.2f}")
