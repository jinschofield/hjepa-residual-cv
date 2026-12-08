# Nov 29: the rebuilt waypoint check against success, and against the benchmark (success ~ E + O fitted per environment).
import json,glob,os,re,sys,numpy as np
from scipy.stats import spearmanr
H='/scratch/js16012/hjepa_home'; I='/scratch/js16012/tmp/info'; A=json.load(open(f'{H}/results/diag/anchor.json'))
def succ(env,arm):
    v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}_fd2/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith('success_rate:')]
    if len(v)!=3: v=[float(l.split()[1]) for f in glob.glob(f"{H}/results/{arm}/{env}_l2_seg/p4[234]/metrics.yaml") for l in open(f) if l.startswith("success_rate:")]
    return float(np.mean(v)) if len(v)==3 else None
z=lambda v:(np.asarray(v,float)-np.mean(v))/(np.std(v) or 1)
def loo(S,X):
    X1=np.column_stack([np.ones(len(S)),X]); p=np.zeros(len(S))
    for i in range(len(S)):
        m=np.arange(len(S))!=i; b,*_=np.linalg.lstsq(X1[m],S[m],rcond=None); p[i]=X1[i]@b
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
def fitr2(S,X):
    X1=np.column_stack([np.ones(len(S)),X]); b,*_=np.linalg.lstsq(X1,S,rcond=None); return float(1-((S-X1@b)**2).sum()/((S-S.mean())**2).sum())
MIN=float(os.environ.get('MINS',15)); grp=lambda a: re.sub(r'_ts4[34]','',a)
W={}
for env in ['ant','fourroom','pusht','cube']:
    W[env]={}
    for f in glob.glob(f'{H}/results/diag/waypoint_{env}_s*.json'): W[env].update(json.load(open(f)))
mets=[(rg,m,st) for rg in ['m2','m4','plan'] for m in ['w1_off_true','wall_off_true','w1_off_path','w1_offstates','w1_progress','w1_size','cost'] for st in ['median']]
def val(r,rg,m,st):
    try: return r[rg]['search'][m][st]
    except KeyError: return None
tab={}
for env in W:
    rows=[]
    for arm,r in W[env].items():
        s=succ(env,arm)
        if s is None or s<MIN: continue
        i=json.load(open(f'{I}/{env}__{arm}_fd2.json')) if os.path.exists(f'{I}/{env}__{arm}_fd2.json') else {}; a=A.get(f'{env}/{arm}')
        rows.append(dict(arm=arm,s=s,E=i.get('mi_inv_pred'),Er=i.get('mi_inv_true'),err=i.get('nmse1'),O=a['disp_x4_median'] if a else None,**{f'{rg}.{m}':val(r,rg,m,st) for rg,m,st in mets}))
    tab[env]=rows
def stats(rows,key,arm_level=False):
    R=[r for r in rows if r.get(key) is not None]
    if arm_level:
        g={}
        for r in R: g.setdefault(grp(r['arm']),[]).append((r['s'],r[key]))
        P=np.array([np.mean(v,0) for v in g.values()])
    else: P=np.array([(r['s'],r[key]) for r in R])
    if len(P)<6: return None
    return spearmanr(P[:,1],P[:,0])[0], np.corrcoef(P[:,1],P[:,0])[0,1], len(P), loo(P[:,0],P[:,1:2])
for lvl in (False,True):
    print(f"\n=== {'one point per ARM (seeds averaged)' if lvl else 'one point per MODEL'}, success >= {MIN}: Spearman rho / Pearson r / R2 / leave-one-out R2 (n).  Sign as measured: negative = lower is better")
    for key in ['E','Er','O','err']+[f'{rg}.{m}' for rg,m,st in mets]:
        cells=[stats(tab[e],key,lvl) for e in tab]
        if all(c is None for c in cells): continue
        sg=[np.sign(c[0]) for c in cells if c]; same='SAME' if len(sg)==4 and abs(sum(sg))==4 else ''
        print(f"{key:20s}"+''.join(f" {c[0]:+.2f}/{c[1]:+.2f}/{c[1]**2:.2f}/{c[3]:+.2f}({c[2]:3d})" if c else f"{'--':>29s}" for c in cells)+'  '+same)
    print("benchmark and combinations on the models that have E, O and the waypoint check: in-sample R2 / leave-one-out R2 (n)")
    for name,keys in [('E + O fitted (benchmark)',['E','O']),('w1_off_path(plan) alone',['plan.w1_off_path']),('w1_off_true(m2) alone',['m2.w1_off_true']),('wall_off_true(m4) alone',['m4.wall_off_true']),
                      ('E + O + w1_off_path(plan)',['E','O','plan.w1_off_path']),('E + O + w1_off_true(m2)',['E','O','m2.w1_off_true']),('w1_off_true(m2)+w1_offstates(plan)',['m2.w1_off_true','plan.w1_offstates']),('w1_off_true(m2)+w1_progress(plan)',['m2.w1_off_true','plan.w1_progress'])]:
        line=f"{name:36s}"
        for e in tab:
            R=[r for r in tab[e] if all(r.get(k) is not None for k in set(keys)|{'E','O','plan.w1_off_path','m2.w1_off_true'})]
            if lvl:
                g={}
                for r in R: g.setdefault(grp(r['arm']),[]).append([r['s']]+[r[k] for k in keys])
                P=np.array([np.mean(v,0) for v in g.values()])
            else: P=np.array([[r['s']]+[r[k] for k in keys] for r in R])
            line+=f"  {fitr2(P[:,0],P[:,1:]):.2f}/{loo(P[:,0],P[:,1:]):+.2f}({len(P):3d})" if len(P)>len(keys)+3 else "       --      "
        print(line)
print("\n=== matched pairs (m2 w1_off_true | m4 wall_off_true | plan w1_off_path | plan w1_offstates | plan w1_progress ; success)")
def show(env,arm,W_=None):
    r=(W_ or W[env]).get(arm); s=succ(env,arm)
    if not r: return f"{arm}: missing"
    g=lambda rg,m: val(r,rg,m,'median')
    return f"{arm:38s} {g('m2','w1_off_true'):.3f} | {g('m4','wall_off_true'):.3f} | {g('plan','w1_off_path'):.3f} | {g('plan','w1_offstates'):.2f} | {g('plan','w1_progress'):+.2f} ; {s if s is None else round(s,1)}"
for env,p in [('ant',''),('fourroom','fourroom_'),('pusht','pusht_'),('cube','cube_')]:
    print('--',env)
    for a in ['l2o_fixed2','l2o_fixed2_ts43','l2o_fixed2_ts44','l2o_fact_fixed2_lam0','l2o_rand_uni','l2o_rand_uni_ts43','l2o_rand_uni_ts44','l2o_rand_uni_nd','l2o_rand_uni_nd_ts43','l2o_rand_uni_nd_ts44','l2o_fact_uni_resid','l2o_fact_uni_resid_ts43','l2o_fact_uni_resid_ts44','l2o_fixed2_rbR0.03','l2o_fixed2_rbR0.1','l2o_fixed2_rbR0.3','l2o_fixed2_mI','l2o_fixed2_mEI']:
        if p+a in W[env]: print('  ',show(env,p+a))
    for f in sorted(glob.glob(f'{H}/results/diag/waypoint_{env}_joint_*.json')):
        d=json.load(open(f))
        for a in d: print('   JOINT',show(env,a,d))
