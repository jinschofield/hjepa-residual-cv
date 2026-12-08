import json,glob,re,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def cv(S,x,groups=None):
    p=np.zeros(len(S)); gs=np.arange(len(S)) if groups is None else groups
    for g in np.unique(gs):
        te=gs==g; tr=~te; b=np.polyfit(x[tr],S[tr],1); p[te]=np.polyval(b,x[te])
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
rng=np.random.default_rng(0)
for env in ['ant','fourroom','pusht','cube']:
    W={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    rows=[]
    for a,r in W.items():
        s=succ(env,a)
        if s is None: continue
        rows.append((a,s,r['m4']['search']['wall_off_true']['median'],r['m2']['search']['w1_off_true']['median']))
    names=[r[0] for r in rows]; S=np.array([r[1] for r in rows]); x=np.array([r[2] for r in rows]); x2=np.array([r[3] for r in rows])
    fam=np.array([re.sub(r'_ts4[34]$','',n) for n in names]); _,gid=np.unique(fam,return_inverse=True)
    for lab,keep in [('all',np.ones(len(S),bool)),('success>=15',S>=15)]:
        s_,x_,g_,x2_=S[keep],x[keep],gid[keep],x2[keep]
        # cluster bootstrap of Spearman
        ug=np.unique(g_); bs=[]
        for _ in range(2000):
            pick=rng.choice(ug,len(ug)); idx=np.concatenate([np.where(g_==g)[0] for g in pick]); 
            if len(np.unique(x_[idx]))>2: bs.append(spearmanr(x_[idx],s_[idx])[0])
        lo,hi=np.percentile(bs,[2.5,97.5])
        print(f"{env:9s} {lab:12s} n={len(s_):3d} families={len(ug):3d}  W(4-step): rho {spearmanr(x_,s_)[0]:+.2f} [{lo:+.2f},{hi:+.2f}]  R2 in-sample {np.corrcoef(x_,s_)[0,1]**2:.2f}  leave-one-model-out {cv(s_,x_):+.2f}  leave-one-family-out {cv(s_,x_,g_):+.2f} | W1(2-step): rho {spearmanr(x2_,s_)[0]:+.2f} LOFO {cv(s_,x2_,g_):+.2f}")
print('--- spread of W across models (success>=15): p10 / median / p90, ratio p90/p10')
for env in ['ant','fourroom','pusht','cube']:
    W={}; T={}; F={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    for f in glob.glob(f'{H}/results/diag/wptail_{env}_s*.json'): T.update(json.load(open(f)))
    for f in glob.glob(f'{H}/results/diag/wpfar_{env}_s*.json'): F.update(json.load(open(f)))
    A=[(r['m4']['search']['wall_off_true']['median'],r['m2']['search']['w1_off_true']['median'],a) for a,r in W.items() if (succ(env,a) or 0)>=15]
    for nm,v in [('W 4-step',np.array([a[0] for a in A])),('W first waypoint',np.array([a[1] for a in A]))]:
        p=np.percentile(v,[10,50,90]); print(f"{env:9s} {nm:18s} n={len(v):3d}  {p[0]:.2f} / {p[1]:.2f} / {p[2]:.2f}   p90/p10 {p[2]/p[0]:.2f}")
    far=np.array([(T[a]['far']['way_xy'] if (env=='ant' and a in T) else F[a]['far']['Wn']) for _,_,a in A if (a in T if env=='ant' else a in F)])
    if len(far): p=np.percentile(far,[10,50,90]); print(f"{env:9s} {'W long trips':18s} n={len(far):3d}  {p[0]:.2f} / {p[1]:.2f} / {p[2]:.2f}   p90/p10 {p[2]/p[0]:.2f}")
    k0=next(iter(W)); 
    if env=='ant': print('stat keys',list(W[k0]['m4']['search']['wall_off_true'].keys()))
