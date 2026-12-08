import json,glob,re,os,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'; I='/scratch/js16012/tmp/info'; A=json.load(open(f'{H}/results/diag/anchor.json'))
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def loo(S,X):
    X1=np.column_stack([np.ones(len(S)),X]); p=np.zeros(len(S))
    for i in range(len(S)):
        m=np.arange(len(S))!=i; b,*_=np.linalg.lstsq(X1[m],S[m],rcond=None); p[i]=X1[i]@b
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
print("per MODEL (success >= 15): rho / r / R2 / leave-one-out R2 (n); then per ARM")
for env in ['ant','fourroom','pusht','cube']:
    W={}
    for f in glob.glob(f'{H}/results/diag/wpfar_{env}_s*.json'): W.update(json.load(open(f)))
    R={a:(succ(env,a),r) for a,r in W.items() if (succ(env,a) or 0)>=15}; print(f"== {env}: {len(W)} models, {len(R)} used")
    if len(R)<8: continue
    for s in ('far','typical','all'):
        for k in ('Wn','W','Wn_mean','left_mean','left_share_over_half','real_Wn'):
            P=np.array([(v,r[s][k]) for v,r in R.values()]); g={}
            for a,(v,r) in R.items(): g.setdefault(re.sub(r'_ts4[34]','',a),[]).append((v,r[s][k]))
            Q=np.array([np.mean(x,0) for x in g.values()]); f=lambda P_: f"{spearmanr(P_[:,1],P_[:,0])[0]:+.2f}/{np.corrcoef(P_[:,1],P_[:,0])[0,1]:+.2f}/{np.corrcoef(P_[:,1],P_[:,0])[0,1]**2:.2f}/{loo(P_[:,0],P_[:,1:2]):+.2f}"
            print(f"  {s:8s} {k:20s} median {np.median(P[:,1]):.2f} [{np.quantile(P[:,1],.1):.2f}-{np.quantile(P[:,1],.9):.2f}]  {f(P)} (n{len(P)})   arm {f(Q)} (n{len(Q)})")
    # benchmark on the common set
    rows=[]
    for a,(v,r) in R.items():
        fi=f'{I}/{env}__{a}_fd2.json'; an=A.get(f'{env}/{a}')
        if os.path.exists(fi) and an:
            i=json.load(open(fi))
            if 'mi_inv_pred' in i: rows.append((v,i['mi_inv_pred'],an['disp_x4_median'],r['far']['Wn'],r['all']['Wn']))
    if len(rows)>8:
        M=np.array(rows); print(f"  common set n={len(M)}: informed empowerment fitted LOO {loo(M[:,0],M[:,1:3]):+.2f} | W far LOO {loo(M[:,0],M[:,3:4]):+.2f} | W all LOO {loo(M[:,0],M[:,4:5]):+.2f}")
