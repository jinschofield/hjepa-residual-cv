import json,glob,re,os,math,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    return float(np.mean(v)) if len(v)==3 else None
def cv(S,x,g):
    p=np.zeros(len(S))
    for q in np.unique(g):
        te=g==q; b=np.polyfit(x[~te],S[~te],1); p[te]=np.polyval(b,x[te])
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
KS=[1,1.25,1.5,2,3,4]; out={}
for env,pre in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    AK=json.load(open(f'{H}/results/diag/anchor_k_{env}.json')); rows=[(k.split('/')[1],succ(env,k.split('/')[1]),v) for k,v in AK.items()]; rows=[r for r in rows if r[1] is not None and r[1]>=15]
    S=np.array([r[1] for r in rows]); _,g=np.unique([re.sub(r'_ts4[34]$','',r[0]) for r in rows],return_inverse=True); o={'n':len(S),'total':len(AK)}
    o['rho']=[round(float(spearmanr([r[2][f'disp_k{k:g}_median'] for r in rows],S)[0]),2) for k in KS]
    for key in ['box','sat0.5','k1.25','k4']:
        x=np.array([r[2][f'disp_{key}_median'] for r in rows]); p=np.percentile(x,[10,50,90]); o[key]={'p':[round(float(q),2) for q in p],'differ':round(float(p[2]/p[0]),2),'rho':round(float(spearmanr(x,S)[0]),2),'lofo':round(cv(S,x,g),2)}
    o['real_sat']=round(float(np.median([r[2]['real_sat_frac'] for r in rows])),2); o['real_d']=round(float(np.median([r[2]['real_dist_to_mean_over_std'] for r in rows])),2)
    def grp(b): 
        v=[AK[f'{env}/{pre}{b}{s}'] for s in ['','_ts43','_ts44'] if f'{env}/{pre}{b}{s}' in AK]; return {k:round(float(np.mean([q[f'disp_{k}_median'] for q in v])),2) for k in ['box','k1.25','k4']} if v else None
    o['nores']=grp('l2o_rand_uni'); o['res']=grp('l2o_fact_uni_resid'); o['fixed']=grp('l2o_fixed2'); out[env]=o
    print(env,json.dumps(o))
json.dump(out,open('/scratch/js16012/tmp/bypass/act_build.json','w'))
