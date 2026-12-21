import json,glob,re,os,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'; A0=json.load(open(f'{H}/results/diag/anchor.json'))
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def cv(S,X,g):
    X=np.asarray(X).reshape(len(S),-1); X1=np.column_stack([np.ones(len(S)),X]); p=np.zeros(len(S))
    for q in np.unique(g):
        te=g==q; b,*_=np.linalg.lstsq(X1[~te],S[~te],rcond=None); p[te]=X1[te]@b
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
z=lambda v:(v-v.mean())/(v.std() or 1)
MK=os.environ.get('MKEY','disp_x4_median')
for env in ['ant','fourroom','pusht','cube']:
    W={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W.update(json.load(open(f)))
    AK=json.load(open(f'{H}/results/diag/anchor_k_{env}.json')) if os.path.exists(f'{H}/results/diag/anchor_k_{env}.json') else {}
    src=AK if (AK and MK in next(iter(AK.values()))) else A0
    k0=next(iter(W))
    if env=='ant': print('plan_code_dist:',W[k0]['m4']['plan_code_dist'] if not isinstance(W[k0]['m4']['plan_code_dist'],dict) else list(W[k0]['m4']['plan_code_dist'].items())[:6], '| w1_size', W[k0]['m2']['search']['w1_size'], 'real', W[k0]['m2']['real']['w1_size'])
    rows=[]
    for a,r in W.items():
        s=succ(env,a); an=src.get(f'{env}/{a}')
        if s is None or s<15 or an is None or MK not in an: continue
        pcd=r['m4']['plan_code_dist']; pcd=pcd['median'] if isinstance(pcd,dict) else pcd
        rows.append((a,s,pcd,r['m4']['search']['wall_off_true']['median'],an[MK]))
    S=np.array([r[1] for r in rows]); X=np.column_stack([z(np.array([r[i] for r in rows])) for i in (2,3,4)]); _,g=np.unique([re.sub(r'_ts4[34]$','',r[0]) for r in rows],return_inverse=True)
    nm=['unreal actions','unreal waypoints (W)','mismatch ('+MK+')']
    print(f"== {env}: {len(S)} models, {g.max()+1} families   [rho / leave-one-family-out R2]")
    for i in range(3): print(f"   {nm[i]:34s} {spearmanr(X[:,i],S)[0]:+.2f} / {cv(S,X[:,i],g):+.2f}")
    m=X.mean(1); print(f"   {'mean of the three (no weights)':34s} {spearmanr(m,S)[0]:+.2f} / {cv(S,m,g):+.2f}")
    print(f"   {'fitted mixture of the three':34s}   -   / {cv(S,X,g):+.2f}   in-sample R2 {1-((S-np.column_stack([np.ones(len(S)),X])@np.linalg.lstsq(np.column_stack([np.ones(len(S)),X]),S,rcond=None)[0])**2).sum()/((S-S.mean())**2).sum():.2f}")
    print(f"   {'fitted: waypoints + mismatch':34s}   -   / {cv(S,X[:,1:],g):+.2f};  actions + waypoints {cv(S,X[:,:2],g):+.2f}")
    print('   corr between the three:', np.round(np.corrcoef(X.T)[np.triu_indices(3,1)],2).tolist())
