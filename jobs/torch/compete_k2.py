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
out={}
for env in ['ant','fourroom','pusht','cube']:
    W={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    AK=json.load(open(f'{H}/results/diag/anchor_k_{env}.json')); rows=[]
    v=list(AK.values()); print(env,'median_true_disp',[round(x['median_true_disp'],3) for x in v[:3]],'disp_box',[round(x['disp_box_median'],3) for x in v[:3]],'disp_k1',[round(x['disp_k1_median'],3) for x in v[:3]])
    for a,r in W.items():
        s=succ(env,a); an=AK.get(f'{env}/{a}'); fi=f'{I}/{env}__{a}_fd2.json'
        if s is None or s<15 or an is None or not os.path.exists(fi): continue
        j=json.load(open(fi)); pe=j.get('nmse1'); E=j.get('mi_inv_pred')
        if pe is None: continue
        base=re.sub(r'^(fourroom|pusht|cube)_','',a)
        rows.append((a,s,r['m4']['search']['wall_off_true']['median'],np.log(pe),an['disp_box_median'],an['disp_k1_median'],an['disp_k4_median'],E if E is not None else np.nan, 'fixed' in base, '_nd' in base, 'resid' in base))
    S=np.array([r[1] for r in rows]); Wv,PE,OB,O1,O4,E=[np.array([r[i] for r in rows],float) for i in (2,3,4,5,6,7)]; _,g=np.unique([re.sub(r'_ts4[34]$','',r[0]) for r in rows],return_inverse=True)
    X=np.column_stack([Wv,OB]); X1=np.column_stack([np.ones(len(S)),X]); b,*_=np.linalg.lstsq(X1,S,rcond=None)
    rel=OB/O1
    print(f"   n={len(S)} fam={g.max()+1} | rho(success, O_box) {spearmanr(OB,S)[0]:+.2f} | rho(success, W) {spearmanr(Wv,S)[0]:+.2f} | slopes W {b[1]:+.1f}, O_box {b[2]:+.1f} | corr(W,O_box) {np.corrcoef(Wv,OB)[0,1]:+.2f} | O_box range {OB.min():.2f}..{OB.max():.2f}")
    print(f"   held-out R2: PE {fit(S,PE,g):+.2f} | W {fit(S,Wv,g):+.2f} | O_box {fit(S,OB,g):+.2f} | W+O_box {fit(S,X,g):+.2f} | O_box/O_real {fit(S,rel,g):+.2f} | in-sample: PE {fit(S,PE):.2f} W+O_box {fit(S,X):.2f}")
    ok=~np.isnan(E)
    if ok.sum()>10:
        zs=lambda v:(v-v.mean())/(v.std() or 1); ie=zs(E[ok])-zs(O4[ok]); print(f"   informed empowerment on the {ok.sum()} with E: held-out {fit(S[ok],ie,g[ok]):+.2f} in-sample {fit(S[ok],ie):.2f}; W+O_box same set held-out {fit(S[ok],X[ok],g[ok]):+.2f} in-sample {fit(S[ok],X[ok]):.2f}")
    fx=np.array([r[8] for r in rows]); nd=np.array([r[9] for r in rows]); rs=np.array([r[10] for r in rows]); hd=(~fx)&(~nd)
    for nm,m in [('fixed',fx),('var+loss',hd&~rs),('no loss',nd),('resid',rs)]:
        if m.sum(): print(f"      {nm:9s} n={m.sum():2d} O_box mean {OB[m].mean():.2f} success {S[m].mean():.1f}")
    out[env]=dict(n=int(len(S)),pe_in=fit(S,PE),pe_out=fit(S,PE,g),wo_in=fit(S,X),wo_out=fit(S,X,g),ob_out=fit(S,OB,g),w_out=fit(S,Wv,g),rho_ob=float(spearmanr(OB,S)[0]))
json.dump(out,open('compete_box.json','w'),indent=1)
