import json, os, glob, numpy as np
I="/scratch/js16012/tmp/info"; succ={}
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p=line.split()
    if len(p)>4 and p[1].endswith("_fd2") and p[2].endswith("_l2_seg"): succ[(p[0],p[1])]=float(p[3])
for e,pre in (("ant",""),("fourroom","fourroom_"),("pusht","pusht_"),("cube","cube_")):
    for a,name in (("fixed2","fixed, plain"),("rand_uni","uniform, plain"),("fact_uni_resid","uniform, predict change"),("fact_uni_lam0","uniform, full bypass"),("fact_uni_noskip","uniform, no skip")):
        v=[]
        for s in ("","_ts43","_ts44"):
            f=f"{I}/{e}__{pre}l2o_{a}{s}_fd2.json"
            if os.path.exists(f): r=json.load(open(f)); v.append(r["mi_inv_pred"]/r["mi_inv_true"])
        if v: print("%-9s %-26s desired/actual ratio: %s   mean %.2f"%(e,name," ".join("%.2f"%x for x in v),np.mean(v)))
    X=[]
    for f in glob.glob(f"{I}/{e}__*l2o_*_fd2.json"):
        r=json.load(open(f)); s=succ.get((e,os.path.basename(f).split("__")[1][:-5]))
        if s is not None and s>=15 and "mi_inv_true" in r: X.append((s,abs(np.log(r["mi_inv_pred"]/r["mi_inv_true"])),r["mi_inv_pred"]/r["mi_inv_true"]))
    X=np.array(X); rk=lambda c: np.argsort(np.argsort(c))
    print("   %s n=%d  Spearman(success, gap between the two) %+.2f   (success, ratio) %+.2f"%(e,len(X),np.corrcoef(rk(X[:,0]),rk(X[:,1]))[0,1],np.corrcoef(rk(X[:,0]),rk(X[:,2]))[0,1]))
