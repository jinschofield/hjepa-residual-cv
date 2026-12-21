import json, glob, os, re
import numpy as np
I="/scratch/js16012/tmp/info"; H="/scratch/js16012/hjepa_home/results"; succ={}
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p=line.split()
    if len(p)>4 and p[1].endswith("_fd2") and p[2].endswith("_l2_seg"): succ[(p[0],p[1][:-4])]=float(p[3])
for d in glob.glob(H+"/*_fd2"):
    n=os.path.basename(d)[:-4]; env="ant" if n.startswith("l2o") else n.split("_")[0]
    v=[float(m.group(1)) for f in glob.glob(f"{d}/{env}_l2_seg/p4*/metrics.yaml") for m in [re.search(r"success_rate:\s*([0-9.]+)",open(f).read())] if m]
    if v and (env,n) not in succ: succ[(env,n)]=sum(v)/len(v)
rk=lambda x: np.argsort(np.argsort(x)).astype(float); rho=lambda a,b: float(np.corrcoef(rk(a),rk(b))[0,1]); r2=lambda a,b: float(np.corrcoef(a,b)[0,1]**2)
z=lambda v:(np.asarray(v,float)-np.mean(v))/(np.std(v) or 1)
K=["on","x1.5","x2","x3","x4","x6","x8"]
for env,name,pre in (("ant","AntMaze",""),("fourroom","FourRoom","fourroom_"),("pusht","Push-T","pusht_"),("cube","Cube","cube_")):
    f=f"{H}/diag/anchor_curve_{env}.json"
    if not os.path.exists(f): print(name,"not done"); continue
    A=json.load(open(f)); S=[];E=[];O={k:[] for k in K}
    for key,a in A.items():
        arm=key.split("/")[1]; s=succ.get((env,arm)); g=f"{I}/{env}__{arm}_fd2.json"
        if s is None or s<15 or not os.path.exists(g): continue
        r=json.load(open(g))
        if "mi_inv_pred" not in r: continue
        S.append(s);E.append(r["mi_inv_pred"]); [O[k].append(a[f"disp_{k}_median"]) for k in K]
    S=np.array(S);E=np.array(E); print(f"{name} n={len(S)}")
    print("   O(k) alone:        "+" | ".join("%s %+.2f/%.2f"%(k.replace('on','x1'),rho(S,np.array(O[k])),r2(S,np.array(O[k]))) for k in K))
    print("   z(E)-z(O(k)):      "+" | ".join("%s %+.2f/%.2f"%(k.replace('on','x1'),rho(S,z(E)-z(O[k])),r2(S,z(E)-z(O[k]))) for k in K))
    print("   growth O(k)-O(1):  "+" | ".join("%s %+.2f/%.2f"%(k,rho(S,np.array(O[k])-np.array(O['on'])),r2(S,np.array(O[k])-np.array(O['on']))) for k in K[1:]))
    for arm in ("fixed2","rand_uni","fact_uni_resid"):
        v=[A.get(f"{env}/{pre}l2o_{arm}{ts}") for ts in ("","_ts43","_ts44")]; v=[x for x in v if x]
        if v: print("   %-15s "%arm+" ".join("%s %.2f"%(k.replace('on','x1'),sum(x[f"disp_{k}_median"] for x in v)/len(v)) for k in K))
