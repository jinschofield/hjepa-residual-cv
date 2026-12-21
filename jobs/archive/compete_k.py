# Nov 30: W + O with O measured at each push size (anchor_k), larger model set; in-sample and leave-one-family-out R2; prediction error on the same models.
import json,glob,re,os,numpy as np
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
KS=['k1','k1.1','k1.25','k1.5','k2','k3','k4','box']; out={}
for env in ['ant','fourroom','pusht','cube']:
    W={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    AK=json.load(open(f'{H}/results/diag/anchor_k_{env}.json')); rows=[]
    for a,r in W.items():
        s=succ(env,a); an=AK.get(f'{env}/{a}'); fi=f'{I}/{env}__{a}_fd2.json'
        if s is None or s<15 or an is None or not os.path.exists(fi): continue
        pe=json.load(open(fi)).get('nmse1')
        if pe is None: continue
        rows.append((a,s,r['m4']['search']['wall_off_true']['median'],np.log(pe))+tuple(an[f'disp_{k}_median']/an['median_true_disp'] if an.get('median_true_disp') and an[f'disp_{k}_median']>5 else an[f'disp_{k}_median'] for k in KS))
    S=np.array([r[1] for r in rows]); Wv=np.array([r[2] for r in rows]); PE=np.array([r[3] for r in rows]); _,g=np.unique([re.sub(r'_ts4[34]$','',r[0]) for r in rows],return_inverse=True)
    print(f"== {env}: {len(S)} models, {g.max()+1} families | prediction error in-sample {fit(S,PE):.2f} held-out {fit(S,PE,g):+.2f} | W alone {fit(S,Wv):.2f} / {fit(S,Wv,g):+.2f}")
    out[env]=dict(n=len(S),pe=[fit(S,PE),fit(S,PE,g)],W=[fit(S,Wv),fit(S,Wv,g)],k={})
    for i,k in enumerate(KS):
        O=np.array([r[4+i] for r in rows]); X=np.column_stack([Wv,O]); out[env]['k'][k]=[fit(S,X),fit(S,X,g),fit(S,O),fit(S,O,g)]
        print(f"   push {k:5s}: W+O in-sample {fit(S,X):.2f} held-out {fit(S,X,g):+.2f} | O alone {fit(S,O):.2f} / {fit(S,O,g):+.2f}")
json.dump(out,open('compete_k.json','w'),indent=1)
