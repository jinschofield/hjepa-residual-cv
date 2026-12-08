import json,glob,re,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def cv(S,x,gs):
    p=np.zeros(len(S))
    for g in np.unique(gs):
        te=gs==g; b=np.polyfit(x[~te],S[~te],1); p[te]=np.polyval(b,x[te])
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
for env in ['ant','fourroom','pusht','cube']:
    T={}; F={}
    for f in glob.glob(f'{H}/results/diag/wptail_{env}_s*.json'): T.update(json.load(open(f)))
    for f in glob.glob(f'{H}/results/diag/wpfar_{env}_s*.json'): F.update(json.load(open(f)))
    src=T if env=='ant' else F; rows=[]
    for a,r in src.items():
        s=succ(env,a)
        if s is None or s<15: continue
        rows.append((a,s,r['far']['way_xy'] if env=='ant' else r['far']['Wn']))
    S=np.array([r[1] for r in rows]); x=np.array([r[2] for r in rows]); _,g=np.unique([re.sub(r'_ts4[34]$','',r[0]) for r in rows],return_inverse=True)
    print(f"{env:9s} long trips n={len(S)} families={g.max()+1} rho {spearmanr(x,S)[0]:+.2f} R2 {np.corrcoef(x,S)[0,1]**2:.2f} leave-one-family-out {cv(S,x,g):+.2f}")
