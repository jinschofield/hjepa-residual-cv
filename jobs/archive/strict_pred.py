# Nov 29: strict predictor test. One point per ARM (training seeds averaged), Spearman and Pearson per environment, sign agreement across environments.
import json,glob,os,re,numpy as np
from scipy.stats import spearmanr,pearsonr
H='/scratch/js16012/hjepa_home'
def succ(env,arm):
    v=[]
    for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml"):
        for l in open(f):
            if l.startswith('success_rate:'): v.append(float(l.split()[1]))
    return np.mean(v) if len(v)==3 else None
def info(env,arm):
    f=f"/scratch/js16012/tmp/info/{env}__{arm}_fd2.json"
    return json.load(open(f)) if os.path.exists(f) else {}
cands={'E imagined':lambda h,i:i.get('mi_inv_pred'),'E real':lambda h,i:i.get('mi_inv_true'),'-pred error':lambda h,i:-i['nmse1'] if 'nmse1' in i else None,
 '-waypoint off real path':lambda h,i:-h['C']['waypoint_to_true_midpoint_rel'],'-waypoint off real states':lambda h,i:-h['C']['waypoint_offmanifold'],
 '-plan code dist to real':lambda h,i:-h['C']['plan_code_dist_to_real'],'-cost of real actions(2 step)':lambda h,i:-h['C']['imagined_cost_real_actions'],
 '-miss of real action':lambda h,i:-h['A']['real action of this state']['miss_of_true_next'],'-box action off states':lambda h,i:-h['A']["anywhere in the planner's box"]['state_offmanifold'],
 'move~code linear R2':lambda h,i:h['B']['linear_r2_of_real_move_on_code'],'-model overlap':lambda h,i:-h['B']['overlap_model_mean_effect']}
out={}
for env in ['ant','fourroom','pusht','cube']:
    d=json.load(open(f"{H}/results/diag/halluc_{env}.json")); rows={}
    for k,h in d.items():
        arm=k.split('/')[1]; s=succ(env,arm)
        if s is None or 'C' not in h: continue
        g=re.sub(r'_ts4[34]$','',arm); i=info(env,arm)
        for c,f in cands.items():
            try: v=f(h,i)
            except Exception: v=None
            rows.setdefault(g,{}).setdefault(c,[]).append(v)
        rows[g].setdefault('s',[]).append(s)
    out[env]={}
    for c in cands:
        x=[];y=[]
        for g,r in rows.items():
            v=[a for a in r[c] if a is not None]
            if len(v)==len(r['s']): x.append(np.mean(v)); y.append(np.mean(r['s']))
        if len(x)>=6: out[env][c]=(spearmanr(x,y)[0],pearsonr(x,y)[0],len(x))
print(f"{'candidate (higher = better)':32s}"+''.join(f"{e:>22s}" for e in out)+'   same sign')
for c in cands:
    cells=[out[e].get(c) for e in out]; 
    sg=[np.sign(x[0]) for x in cells if x]; ok='YES' if len(sg)==4 and all(s>0 for s in sg) else ('neg4' if len(sg)==4 and all(s<0 for s in sg) else 'no')
    print(f"{c:32s}"+''.join(f"  {x[0]:+.2f} / {x[1]:+.2f} (n{x[2]:2d})" if x else f"{'--':>22s}" for x in cells)+'   '+ok)
print()
from itertools import combinations
def z(a): a=np.array(a,float); return (a-a.mean())/(a.std()+1e-9)
for env in out:
    d=json.load(open(f"{H}/results/diag/halluc_{env}.json")); R={}
    for k,h in d.items():
        arm=k.split('/')[1]; s=succ(env,arm); i=info(env,arm)
        if s is None or 'C' not in h or 'mi_inv_true' not in i: continue
        g=re.sub(r'_ts4[34]$','',arm); R.setdefault(g,[]).append((s,i['mi_inv_true'],i['mi_inv_pred'],-h['C']['waypoint_to_true_midpoint_rel'],-i['nmse1']))
    A=np.array([np.mean(v,0) for v in R.values()]); s=A[:,0]
    f=lambda x:(spearmanr(x,s)[0],pearsonr(x,s)[0])
    print(f"{env:9s} n{len(s):2d}  E_real %+.2f/%+.2f  wayp %+.2f/%+.2f  z(E_real)+z(wayp) %+.2f/%+.2f  z(E_imag)+z(wayp) %+.2f/%+.2f  z(E_real)+z(-err) %+.2f/%+.2f"%(*f(A[:,1]),*f(A[:,3]),*f(z(A[:,1])+z(A[:,3])),*f(z(A[:,2])+z(A[:,3])),*f(z(A[:,1])+z(A[:,4]))))
    print('   arms:',' '.join(f"{g}:{np.mean([v[0] for v in r]):.0f}" for g,r in R.items())[:400])
print()
for env in out:
    d=json.load(open(f"{H}/results/diag/halluc_{env}.json")); R={}
    for k,h in d.items():
        arm=k.split('/')[1]; s=succ(env,arm)
        if s is None or 'C' not in h or re.search(r'lam(1|10)$',re.sub(r'_ts4[34]$','',arm)): continue
        R.setdefault(re.sub(r'_ts4[34]$','',arm),[]).append((s,-h['C']['waypoint_to_true_midpoint_rel']))
    A=np.array([np.mean(v,0) for v in R.values()]); print(env,'no lam>=1 arms: n',len(A),'wayp rho %+.2f r %+.2f'%(spearmanr(A[:,1],A[:,0])[0],pearsonr(A[:,1],A[:,0])[0]), ' range of measure %.2f..%.2f'%(-A[:,1].max(),-A[:,1].min()))
