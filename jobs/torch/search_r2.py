"""Search every per-model measure on disk for one whose relation to planning success is strong in ALL four environments.
Reports, per measure: signed Pearson r and R^2 per environment, the minimum R^2 over environments among sign-consistent measures,
and a permutation estimate of how large that minimum gets by chance when this many measures are searched.  Also the noise ceiling:
the share of between-model variance in success that is not planner-seed noise."""
import json, glob, os, re, sys
import numpy as np
H="/scratch/js16012/hjepa_home/results"; I="/scratch/js16012/tmp/info"; rng=np.random.default_rng(0)
succ={}; per={}
def add(env,n,vals):
    if vals: succ[(env,n)]=float(np.mean(vals)); per[(env,n)]=vals
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p=line.split()
    if len(p)>4 and p[1].endswith("_fd2") and p[2].endswith("_l2_seg"): add(p[0],p[1][:-4],[float(x.split(":")[1].split("/")[0]) for x in p[5:] if ":" in x])
for d in glob.glob(H+"/*_fd2"):
    n=os.path.basename(d)[:-4]; env="ant" if n.startswith("l2o") else n.split("_")[0]
    v=[float(m.group(1)) for f in sorted(glob.glob(f"{d}/{env}_l2_seg/p4*/metrics.yaml")) for m in [re.search(r"success_rate:\s*([0-9.]+)",open(f).read())] if m]
    if v and (env,n) not in succ: add(env,n,v)
ENV=(("ant","AntMaze"),("fourroom","FourRoom"),("pusht","Push-T"),("cube","Cube"))
def flat(d,pre=""):
    o={}
    for k,v in d.items():
        if isinstance(v,dict): o.update(flat(v,pre+k+"."))
        elif isinstance(v,(int,float)) and not isinstance(v,bool) and np.isfinite(v): o[pre+k]=float(v)
    return o
T={}
for env,_ in ENV:
    rows={}
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm=os.path.basename(f).split("__")[1][:-9]
        if succ.get((env,arm),0)<15: continue
        rows[arm]={"info."+k:v for k,v in flat(json.load(open(f))).items()}
    for src,tag in (("anchor.json","anchor."),(f"offemp_{env}.json","off."),(f"anchor_curve_{env}.json","curve.")):
        p=f"{H}/diag/{src}"
        if not os.path.exists(p): continue
        for key,v in json.load(open(p)).items():
            e,arm=key.split("/",1)
            if e==env and arm in rows: rows[arm].update({tag+k:x for k,x in flat(v).items()})
    T[env]=rows
feats=None
for env,_ in ENV:
    fs=None
    for arm,r in T[env].items(): fs=set(r) if fs is None else fs & set(r)
    feats=fs if feats is None else feats & fs
drop=("held","n","k","n_states","version","n_test","factored","median_true","seed")
feats=sorted(f for f in feats if f.split(".")[-1] not in drop)
# derived: informed scores
def col(env,f): return np.array([T[env][a][f] for a in sorted(T[env])])
S={env:np.array([succ[(env,a)] for a in sorted(T[env])]) for env,_ in ENV}
print("models:", {n:len(S[e]) for e,n in ENV}, "| measures searched:", len(feats))
print("noise ceiling (share of between-model variance in success that is not planner-seed noise):")
for env,name in ENV:
    w=np.mean([np.var(per[(env,a)],ddof=1)/len(per[(env,a)]) for a in sorted(T[env]) if len(per[(env,a)])>1]); b=np.var(S[env],ddof=1)
    print(f"   {name}: success sd across models {np.sqrt(b):.1f}, standard error of one model's mean {np.sqrt(w):.1f}, ceiling R^2 about {max(0,1-w/b):.2f}")
def r(a,b):
    if np.std(a)==0: return 0.0
    return float(np.corrcoef(a,b)[0,1])
R={f:[r(col(env,f),S[env]) for env,_ in ENV] for f in feats}
def score(rs): return min(x*x for x in rs) if (all(x>0 for x in rs) or all(x<0 for x in rs)) else 0.0
rank=sorted(feats,key=lambda f:-score(R[f]))
print("top measures by the smallest R^2 over the four environments (same sign in all four); r per environment AntMaze, FourRoom, Push-T, Cube:")
for f in rank[:12]: print("   %-34s min R^2 %.2f | r %s"%(f,score(R[f])," ".join("%+.2f"%x for x in R[f])))
best=score(R[rank[0]]); null=[]
for _ in range(300):
    P={env:rng.permutation(S[env]) for env,_ in ENV}
    null.append(max(score([r(col(env,f),P[env]) for env,_ in ENV]) for f in feats))
print(f"by chance, searching {len(feats)} measures, the best such minimum is median {np.median(null):.2f}, 95th percentile {np.quantile(null,0.95):.2f}; observed best {best:.2f}")
print("best single measure per environment (any sign):")
for i,(env,name) in enumerate(ENV):
    b=sorted(feats,key=lambda f:-R[f][i]**2)[:4]; print("   "+name+": "+" | ".join("%s %+.2f (R^2 %.2f)"%(f,R[f][i],R[f][i]**2) for f in b))

# ---- pairs of measures: leave-one-out R^2 of a two-measure linear fit, standardised within environment; both coefficients must keep their sign in all four
def loo_r2(X,y):
    X=np.column_stack([np.ones(len(y)),X]); Hm=X@np.linalg.pinv(X.T@X)@X.T; res=(y-Hm@y)/(1-np.clip(np.diag(Hm),0,0.999)); return 1-float((res**2).sum()/((y-y.mean())**2).sum()), np.linalg.lstsq(X,y,rcond=None)[0][1:]
Z={env:{f:(col(env,f)-col(env,f).mean())/(col(env,f).std() or 1) for f in feats} for env,_ in ENV}
use=[f for f in feats if all(np.std(col(env,f))>0 for env,_ in ENV)]
def pair_search(Sd):
    best=(-9,None)
    for i in range(len(use)):
        for j in range(i+1,len(use)):
            out=[loo_r2(np.column_stack([Z[env][use[i]],Z[env][use[j]]]),Sd[env]) for env,_ in ENV]
            sg=np.sign(np.array([o[1] for o in out]))
            if not (np.all(sg==sg[0])): continue
            m=min(o[0] for o in out)
            if m>best[0]: best=(m,(use[i],use[j],[round(o[0],2) for o in out],[int(x) for x in sg[0]]))
    return best
b=pair_search(S); print("best PAIR of measures, leave-one-out R^2 (min over environments) %.2f:"%b[0], b[1])
null=[pair_search({env:rng.permutation(S[env]) for env,_ in ENV})[0] for _ in range(40)]
print("by chance the best pair reaches median %.2f, 95th percentile %.2f"%(np.median(null),np.quantile(null,0.95)))
