import json,glob,re,os,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'; I='/scratch/js16012/tmp/info'
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def fit(S,X,g=None):
    X=np.asarray(X,float).reshape(len(S),-1); X1=np.column_stack([np.ones(len(S)),X])
    if g is None: b,*_=np.linalg.lstsq(X1,S,rcond=None); p=X1@b
    else:
        p=np.zeros(len(S))
        for q in np.unique(g):
            te=g==q; b,*_=np.linalg.lstsq(X1[~te],S[~te],rcond=None); p[te]=X1[te]@b
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
print('== direction of the imagined change for a REAL action: cosine with the true change (1 = same direction), and size ratio')
for env,pre,arms in [('ant','',['l2o_fixed2','l2o_fact_fixed2_resid','l2o_rand_uni','l2o_fact_uni_resid']),('fourroom','fourroom_',['l2o_fixed2','l2o_fact_fixed2_resid','l2o_rand_uni','l2o_fact_uni_resid']),('pusht','pusht_',['l2o_fixed2','l2o_fact_fixed2_resid','l2o_rand_uni','l2o_fact_uni_resid']),('cube','cube_',['l2o_fixed2','l2o_fact_fixed2_resid','l2o_rand_uni','l2o_fact_uni_resid']),('droid','droid_',['l2o_fixed3_idm','l2o_rand_uni_idm','l2o_fact_uni_resid_idm'])]:
    A=json.load(open(f'{H}/results/diag/anchor_k_{env}.json'))
    for a in arms:
        v=[A[k] for k in [f'{env}/{pre}{a}',f'{env}/{pre}{a}_ts43',f'{env}/{pre}{a}_ts44'] if k in A]
        if v: print(f"   {env:9s} {a:24s} n={len(v)} cos {np.mean([x['cos_pred_true_change'] for x in v]):.3f}  size {np.mean([x['pred_over_true_norm'] for x in v]):.2f}")
print('== across models: does the cosine go with success? (leave-one-family-out R2, rank correlation)')
for env in ['ant','fourroom','pusht','cube']:
    W={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    AK=json.load(open(f'{H}/results/diag/anchor_k_{env}.json')); rows=[]
    for a,r in W.items():
        s=succ(env,a); an=AK.get(f'{env}/{a}')
        if s is None or s<15 or an is None: continue
        rows.append((a,s,r['m4']['search']['wall_off_true']['median'],an['disp_box_median'],an['cos_pred_true_change'],'resid' in a))
    S=np.array([r[1] for r in rows]); Wv,OB,C=[np.array([r[i] for r in rows],float) for i in (2,3,4)]; rs=np.array([r[5] for r in rows]); _,g=np.unique([re.sub(r'_ts4[34]$','',r[0]) for r in rows],return_inverse=True)
    print(f"   {env:9s} n={len(S)} | cos: rho {spearmanr(C,S)[0]:+.2f}, held-out R2 {fit(S,C,g):+.2f} | W + in-range move {fit(S,np.column_stack([Wv,OB]),g):+.2f} | + cos {fit(S,np.column_stack([Wv,OB,C]),g):+.2f} | cos range {C.min():.2f}..{C.max():.2f} | residual models {C[rs].mean() if rs.any() else float('nan'):.3f} vs others {C[~rs].mean():.3f} | corr(cos,W) {np.corrcoef(C,Wv)[0,1]:+.2f}")
