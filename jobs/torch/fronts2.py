# Nov 29: how should the measures be combined?  Compare ways of adding route (W), far-trip route and action (O).
import json,glob,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'; A=json.load(open(f'{H}/results/diag/anchor.json'))
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def loo(S,X):
    X=np.asarray(X).reshape(len(S),-1); X1=np.column_stack([np.ones(len(S)),X]); p=np.zeros(len(S))
    for i in range(len(S)):
        m=np.arange(len(S))!=i; b,*_=np.linalg.lstsq(X1[m],S[m],rcond=None); p[i]=X1[i]@b
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
z=lambda v:(v-v.mean())/(v.std() or 1)
D={}
for env in ['ant','fourroom','pusht','cube']:
    W={}; F={}; T={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    for f in glob.glob(f'{H}/results/diag/wpfar_{env}_s*.json'): F.update(json.load(open(f)))
    for f in glob.glob(f'{H}/results/diag/wptail_{env}_s*.json'): T.update(json.load(open(f)))
    rows=[]
    for a,r in W.items():
        s=succ(env,a); an=A.get(f'{env}/{a}')
        if s is None or s<15 or an is None or a not in F: continue
        far=T[a]['far']['way_xy'] if (env=='ant' and a in T) else F[a]['far']['Wn']
        rows.append((s,r['m4']['search']['wall_off_true']['median'],far,an['disp_x4_median']))
    D[env]=np.array(rows)
story={'ant':1,'fourroom':2,'pusht':0,'cube':0}
print('unseen R2 (rank correlation)            ant        fourroom      pusht       cube')
out={}
def add(name,fn):
    out[name]=[]
    for env,M in D.items():
        S=M[:,0]; R=M[:,1:]; Z=np.column_stack([z(R[:,i]) for i in range(3)]); v=fn(env,R,Z)
        if v.ndim==1: out[name].append((loo(S,v),spearmanr(v,S)[0]))
        else: out[name].append((loo(S,v),float('nan')))
    print(f"{name:38s}"+"  ".join(f"{a:+.2f} ({b:+.2f})" for a,b in out[name]))
add('mean of route, far, action (z)',lambda e,R,Z:Z.mean(1))
add('mean of route, action (z)',lambda e,R,Z:Z[:,[0,2]].mean(1))
add('mean of far, action (z)',lambda e,R,Z:Z[:,[1,2]].mean(1))
add('route + action, raw real moves',lambda e,R,Z:R[:,0]+R[:,2])
add('far + action, raw real moves',lambda e,R,Z:R[:,1]+R[:,2])
add('route x action product, raw',lambda e,R,Z:R[:,0]*R[:,2])
add('worst of route, action (z)',lambda e,R,Z:Z[:,[0,2]].max(1))
add('the one the story names per env',lambda e,R,Z:Z[:,story[e]])
add('fitted weights: route, action',lambda e,R,Z:Z[:,[0,2]])
add('fitted weights: route, far, action',lambda e,R,Z:Z)
print('n models',[len(M) for M in D.values()])
# weights learned on the other three environments (success standardised within env), tested on the fourth
for cols,nm in [([0,2],'route, action'),([0,1,2],'route, far, action')]:
    res=[]
    for env in D:
        Xtr=np.vstack([np.column_stack([z(D[e][:,1+i]) for i in cols]) for e in D if e!=env]); ytr=np.concatenate([z(D[e][:,0]) for e in D if e!=env])
        b,*_=np.linalg.lstsq(Xtr,ytr,rcond=None); M=D[env]; v=np.column_stack([z(M[:,1+i]) for i in cols])@b
        res.append((loo(M[:,0],v),spearmanr(v,M[:,0])[0],np.round(b,2).tolist()))
    print(f"weights from the other 3 envs: {nm:20s}"+"  ".join(f"{a:+.2f} ({r:+.2f}) w={w}" for a,r,w in res))
# correlation between the measures themselves
for env,M in D.items(): print(env,'corr route~far %.2f route~action %.2f far~action %.2f'%(np.corrcoef(M[:,1],M[:,2])[0,1],np.corrcoef(M[:,1],M[:,3])[0,1],np.corrcoef(M[:,2],M[:,3])[0,1]))
