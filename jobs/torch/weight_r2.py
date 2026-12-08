import json, glob, os, re
import numpy as np
I="/scratch/js16012/tmp/info"; A=json.load(open("/scratch/js16012/hjepa_home/results/diag/anchor.json")); succ={}
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p=line.split()
    if len(p)>4 and p[1].endswith("_fd2") and p[2].endswith("_l2_seg"): succ[(p[0],p[1][:-4])]=float(p[3])
for d in glob.glob("/scratch/js16012/hjepa_home/results/*_fd2"):
    n=os.path.basename(d)[:-4]; env="ant" if n.startswith("l2o") else n.split("_")[0]
    v=[float(m.group(1)) for f in glob.glob(f"{d}/{env}_l2_seg/p4*/metrics.yaml") for m in [re.search(r"success_rate:\s*([0-9.]+)",open(f).read())] if m]
    if v and (env,n) not in succ: succ[(env,n)]=sum(v)/len(v)
z=lambda v:(np.asarray(v,float)-np.mean(v))/(np.std(v) or 1)
r2=lambda a,b: float(np.corrcoef(a,b)[0,1]**2)
def fit(S,X):
    X=np.column_stack([np.ones(len(S)),X]); b,*_=np.linalg.lstsq(X,S,rcond=None); return b,float(1-(S-X@b).var()/S.var())
def loo(S,X):
    X1=np.column_stack([np.ones(len(S)),X]); p=np.zeros(len(S))
    for i in range(len(S)):
        m=np.arange(len(S))!=i; b,*_=np.linalg.lstsq(X1[m],S[m],rcond=None); p[i]=X1[i]@b
    return float(1-((S-p)**2).sum()/((S-S.mean())**2).sum())
D={}
for env,name in (("ant","AntMaze"),("fourroom","FourRoom"),("pusht","Push-T"),("cube","Cube")):
    S=[];E=[];O=[]
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm=os.path.basename(f).split("__")[1][:-9]; r=json.load(open(f)); a=A.get(f"{env}/{arm}"); s=succ.get((env,arm))
        if s is None or s<15 or a is None or "mi_inv_pred" not in r: continue
        S.append(s);E.append(r["mi_inv_pred"]);O.append(a["disp_x4_median"])
    S=np.array(S); zE=z(E); zO=z(O); D[name]=(S,zE,zO)
    b,R=fit(S,np.column_stack([zE,zO])); th=np.degrees(np.arctan2(-b[2],b[1]))
    ws=np.linspace(0,1,101); best=max(ws,key=lambda w:r2(S,w*zE-(1-w)*zO))
    print(f"{name} n={len(S)} | equal weights R2 {r2(S,zE-zO):.2f} (LOO {loo(S,(zE-zO)[:,None]):.2f}) | E alone {r2(S,zE):.2f} | O alone {r2(S,zO):.2f} | best weights: E {b[1]:+.1f}, O {b[2]:+.1f} points per sd -> share on E {best:.2f}, R2 {R:.2f} (LOO {loo(S,np.column_stack([zE,zO])):.2f}) | corr(E,O) {np.corrcoef(zE,zO)[0,1]:+.2f}")
print("one shared weight for all four environments (share on E, rest on -O): mean R2")
ws=np.linspace(0,1,21); 
for w in ws[::2]: print(f"   w_E {w:.1f}: "+" ".join(f"{n} {r2(S,w*zE-(1-w)*zO):.2f}" for n,(S,zE,zO) in D.items())+f" | mean {np.mean([r2(S,w*zE-(1-w)*zO) for S,zE,zO in D.values()]):.3f}")
print("E alone, Pearson r and Spearman rho with success; LOO R2")
rk=lambda x: np.argsort(np.argsort(x)).astype(float)
for n,(S,zE,zO) in D.items(): print(f"   {n} n={len(S)}: r {np.corrcoef(S,zE)[0,1]:+.2f} R2 {r2(S,zE):.2f} rho {np.corrcoef(rk(S),rk(zE))[0,1]:+.2f} LOO {loo(S,zE[:,None]):.2f} | informed rho {np.corrcoef(rk(S),rk(zE-zO))[0,1]:+.2f}")
