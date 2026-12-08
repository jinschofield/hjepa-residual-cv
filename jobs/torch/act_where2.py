import json,glob,re,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def cv(S,x,g):
    p=np.zeros(len(S))
    for q in np.unique(g):
        te=g==q; b=np.polyfit(x[~te],S[~te],1); p[te]=np.polyval(b,x[te])
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
out={}
for env in ['ant','fourroom','pusht','cube']:
    W={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    rows=[(a,succ(env,a),r) for a,r in W.items()]; rows=[r for r in rows if r[1] is not None and r[1]>=15]
    S=np.array([r[1] for r in rows]); _,g=np.unique([re.sub(r'_ts4[34]$','',r[0]) for r in rows],return_inverse=True); out[env]={}
    for reg in ['m2','m4']:
        x=np.array([r[2][reg]['plan_code_dist'] for r in rows],float); p=np.percentile(x,[10,50,90])
        out[env][reg]=dict(p=[round(float(q),1) for q in p],differ=round(float(p[2]/p[0]),2),rho=round(float(spearmanr(x,S)[0]),2),lofo=round(cv(S,x,g),2),n=len(S))
        print(f"{env:9s} {reg} plan_code_dist n={len(S)} p10/50/90 {p[0]:.1f}/{p[1]:.1f}/{p[2]:.1f} differ {p[2]/p[0]:.2f}x rho {spearmanr(x,S)[0]:+.2f} LOFO {cv(S,x,g):+.2f}")
json.dump(out,open('/scratch/js16012/tmp/bypass/act_where2.json','w'))
