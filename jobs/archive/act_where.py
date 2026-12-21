import json,glob,re,os,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'; A0=json.load(open(f'{H}/results/diag/anchor.json'))
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def cv(S,x,g):
    p=np.zeros(len(S))
    for q in np.unique(g):
        te=g==q; b=np.polyfit(x[~te],S[~te],1); p[te]=np.polyval(b,x[te])
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
for env in ['ant','fourroom','pusht','cube']:
    AK=json.load(open(f'{H}/results/diag/anchor_k_{env}.json')) if os.path.exists(f'{H}/results/diag/anchor_k_{env}.json') else {}
    for src,keys,lab in [(A0,['disp_on_median','disp_x2_median','disp_x4_median'],'old'),(AK,['disp_k1_median','disp_k1.25_median','disp_k1.5_median','disp_k2_median','disp_k3_median','disp_k4_median','disp_box_median','disp_sat0.25_median','disp_sat0.5_median','disp_sat0.75_median'],'new')]:
        rows=[(k.split('/')[1],succ(env,k.split('/')[1]),v) for k,v in src.items() if k.startswith(env+'/')]; rows=[r for r in rows if r[1] is not None and r[1]>=15]
        if len(rows)<8: print(env,lab,'models',len(rows)); continue
        S=np.array([r[1] for r in rows]); _,g=np.unique([re.sub(r'_ts4[34]$','',r[0]) for r in rows],return_inverse=True)
        print(f"== {env} {lab}: {len(S)} models, {g.max()+1} families")
        for k in keys:
            if k not in rows[0][2]: continue
            x=np.array([r[2][k] for r in rows]); p=np.percentile(x,[10,50,90]); print(f"   {k:22s} p10/50/90 {p[0]:.2f}/{p[1]:.2f}/{p[2]:.2f}  differ {p[2]/p[0]:.2f}x  rho {spearmanr(x,S)[0]:+.2f}  LOFO R2 {cv(S,x,g):+.2f}")
        if lab=='new': print('   real: dist_to_mean/std', round(float(np.median([r[2]['real_dist_to_mean_over_std'] for r in rows])),2),'sat_frac',round(float(np.median([r[2]['real_sat_frac'] for r in rows])),3))
