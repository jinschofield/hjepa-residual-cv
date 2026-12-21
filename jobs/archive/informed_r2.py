import json, glob, os, re, math
import numpy as np
I="/scratch/js16012/tmp/info"; A=json.load(open("/scratch/js16012/hjepa_home/results/diag/anchor.json")); succ={}
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p=line.split()
    if len(p)>4 and p[1].endswith("_fd2") and p[2].endswith("_l2_seg"): succ[(p[0],p[1][:-4])]=float(p[3])
for d in glob.glob("/scratch/js16012/hjepa_home/results/*_fd2"):
    n=os.path.basename(d)[:-4]; env="ant" if n.startswith("l2o") else n.split("_")[0]
    v=[float(m.group(1)) for f in glob.glob(f"{d}/{env}_l2_seg/p4*/metrics.yaml") for m in [re.search(r"success_rate:\s*([0-9.]+)",open(f).read())] if m]
    if v and (env,n) not in succ: succ[(env,n)]=sum(v)/len(v)
def rk(x): return np.argsort(np.argsort(x)).astype(float)
def rho(a,b): return float(np.corrcoef(rk(a),rk(b))[0,1])
def r2(a,b): return float(np.corrcoef(a,b)[0,1]**2)
def z(v): v=np.asarray(v,float); return (v-v.mean())/(v.std() or 1)
def mr2(S,*X):
    X=np.column_stack([np.ones(len(S))]+[np.asarray(x,float) for x in X]); b,*_=np.linalg.lstsq(X,S,rcond=None); res=S-X@b; return float(1-res.var()/S.var())
print("columns: Spearman rho / Pearson R^2 with success")
for env,name in (("ant","AntMaze"),("fourroom","FourRoom"),("pusht","Push-T"),("cube","Cube")):
    S=[];E=[];O1=[];O2=[];O4=[]
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm=os.path.basename(f).split("__")[1][:-9]; r=json.load(open(f)); a=A.get(f"{env}/{arm}"); s=succ.get((env,arm))
        if s is None or s<15 or a is None or "mi_inv_pred" not in r: continue
        S.append(s);E.append(r["mi_inv_pred"]);O1.append(a["disp_on_median"]);O2.append(a["disp_x2_median"]);O4.append(a["disp_x4_median"])
    S=np.array(S);E=np.array(E);O1=np.array(O1);O2=np.array(O2);O4=np.array(O4)
    f=lambda x:"%+.2f / %.2f"%(rho(S,x),r2(S,x))
    print(f"{name} n={len(S)}")
    print(f"   E {f(E)} | O(1) {f(O1)} | O(2) {f(O2)} | O(4) {f(O4)}")
    print(f"   z(E)-z(O1) {f(z(E)-z(O1))} | z(E)-z(O2) {f(z(E)-z(O2))} | z(E)-z(O4) {f(z(E)-z(O4))}")
    print(f"   growth O2-O1 {f(O2-O1)} | growth O4-O1 {f(O4-O1)} | z(E)-z(O4-O1) {f(z(E)-z(O4-O1))}")
    print(f"   two-variable R^2 of success on (E,O1) {mr2(S,E,O1):.2f} | (E,O2) {mr2(S,E,O2):.2f} | (E,O4) {mr2(S,E,O4):.2f} | E alone {mr2(S,E):.2f}")
