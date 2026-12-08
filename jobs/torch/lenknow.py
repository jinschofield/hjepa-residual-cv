import json,glob,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
out={}
for env in ['ant','fourroom','pusht','cube']:
    d=json.load(open(f'{H}/results/diag/lenaxis_{env}.json')); P=[]
    for a,r in d.items():
        if r['d_max']<3: continue
        s=succ(env,a)
        if s is None: continue
        g='resid' if 'resid' in a else ('nohead' if '_nd' in a else 'head'); P.append((r['len_knn_acc'],s,g,a))
    x=np.array([p[0] for p in P]); y=np.array([p[1] for p in P]); nr=np.array([p[2]!='resid' for p in P])
    print(f"{env:9s} n={len(P)} all: rho {spearmanr(x,y)[0]:+.2f} R2 {np.corrcoef(x,y)[0,1]**2:.2f} | without residual models n={nr.sum()}: rho {spearmanr(x[nr],y[nr])[0]:+.2f} R2 {np.corrcoef(x[nr],y[nr])[0,1]**2:.2f}")
    for g in ['nohead','head','resid']: print('    ',g,[(round(p[0],2),round(p[1],1)) for p in P if p[2]==g])
    out[env]=[[round(p[0],3),round(p[1],1),p[2]] for p in P]
json.dump(out,open('/scratch/js16012/tmp/bypass/lenknow.json','w'))
