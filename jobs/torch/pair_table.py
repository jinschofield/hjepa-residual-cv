import json, os, glob
I="/scratch/js16012/tmp/info"
for e,pre in (("ant",""),("fourroom","fourroom_"),("pusht","pusht_"),("cube","cube_")):
    for a,name in (("fixed2","fixed, plain"),("fact_fixed2_resid","fixed, predict change"),("rand_uni","uniform, plain"),("fact_uni_resid","uniform, predict change"),("fact_uni_lam0","uniform, full bypass"),("fact_uni_noskip","uniform, no skip")):
        v=[]
        for s in ("","_ts43","_ts44"):
            f=f"{I}/{e}__{pre}l2o_{a}{s}_fd2.json"
            if os.path.exists(f): r=json.load(open(f)); v.append("%.2f/%.2f"%(r["mi_inv_true"],r["mi_inv_pred"]))
        if v: print("%-9s %-26s true-pair/predicted-pair: %s"%(e,name," ".join(v)))
for f in sorted(glob.glob(f"{I}/joint__*.json")):
    r=json.load(open(f)); print("JOINT %-40s %.2f/%.2f"%(os.path.basename(f)[7:-5],r["mi_inv_true"],r["mi_inv_pred"]))
