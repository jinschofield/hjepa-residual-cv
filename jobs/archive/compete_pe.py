# Nov 30: predictors built from the fix slide (W, O, length loss) against informed empowerment, leave-one-family-out R2 per environment, common model set.
import json,glob,re,os,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'; I='/scratch/js16012/tmp/info'; A0=json.load(open(f'{H}/results/diag/anchor.json'))
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def cv(S,X,g):
    X=np.asarray(X,float).reshape(len(S),-1); X1=np.column_stack([np.ones(len(S)),X]); p=np.zeros(len(S))
    for q in np.unique(g):
        te=g==q; b,*_=np.linalg.lstsq(X1[~te],S[~te],rcond=None); p[te]=X1[te]@b
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
z=lambda v:(v-v.mean())/(v.std() or 1)
out={}
for env in ['ant','fourroom','pusht','cube']:
    W={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    rows=[]; miss=dict(succ=0,info=0,anchor=0)
    for a,r in W.items():
        s=succ(env,a); an=A0.get(f'{env}/{a}'); fi=f'{I}/{env}__{a}_fd2.json'
        if s is None or s<15: miss['succ']+=1; continue
        if an is None or 'disp_x4_median' not in an: miss['anchor']+=1; continue
        if not os.path.exists(fi): miss['info']+=1; continue
        _r=json.load(open(fi)); E=_r.get('mi_inv_pred'); PE=_r.get('nmse1')
        if E is None: miss['info']+=1; continue
        base=re.sub(r'^(fourroom|pusht|cube)_','',a); fixed='fixed' in base; head=(not fixed) and ('_nd' not in base)
        rows.append((a,s,r['m4']['search']['wall_off_true']['median'],an['disp_x4_median'],E,float(head),float('resid' in base),np.log(PE)))
    S=np.array([r[1] for r in rows]); Wv,O,E,Hd,Rs=[np.array([r[i] for r in rows]) for i in (2,3,4,5,6)]
    _,g=np.unique([re.sub(r'_ts4[34]$','',r[0]) for r in rows],return_inverse=True)
    PEv=np.array([r[7] for r in rows])
    P={'prediction error (log eps)':PEv,'informed empowerment z(E)-z(O)':z(E)-z(O),'informed empowerment fitted (E, O)':np.column_stack([E,O]),'W':Wv,'O':O,'W + O':np.column_stack([Wv,O]),
       'length loss flag':Hd,'W + O + length loss flag':np.column_stack([Wv,O,Hd]),'W + O + E':np.column_stack([Wv,O,E]),'W + O + flag + E':np.column_stack([Wv,O,Hd,E])}
    print(f"== {env}: {len(S)} models, {g.max()+1} families (skipped {miss}); with length loss {int(Hd.sum())}, residual {int(Rs.sum())}"); out[env]={'n':len(S)}
    for k,X in P.items():
        X2=np.asarray(X).reshape(len(S),-1); X1=np.column_stack([np.ones(len(S)),X2]); b,*_=np.linalg.lstsq(X1,S,rcond=None); ins=1-((S-X1@b)**2).sum()/((S-S.mean())**2).sum()
        rho=spearmanr(X2[:,0],S)[0] if X2.shape[1]==1 else float('nan'); lo=cv(S,X,g); out[env][k]=dict(lofo=lo,ins=float(ins))
        print(f"   {k:36s} LOFO R2 {lo:+.2f} | in-sample R2 {ins:.2f}"+(f" | rho {rho:+.2f}" if X2.shape[1]==1 else ''))
json.dump(out,open('/scratch/js16012/tmp/bypass/compete2.json','w'),indent=1)
