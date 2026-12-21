import glob, re, os, collections
H="/scratch/js16012/hjepa_home/results"
def succ(f):
    for l in open(f):
        m=re.match(r"\s*success_rate:\s*([0-9.]+)",l)
        if m: return float(m.group(1))
rows=collections.defaultdict(dict)
for d in sorted(glob.glob(f"{H}/diag/clip/*_fd2_s*")):
    n=os.path.basename(d); arm,sg=n.rsplit("_fd2_s",1); v=[succ(f) for f in sorted(glob.glob(d+"/p4*/metrics.yaml"))]; v=[x for x in v if x is not None]
    if v: rows[arm]["s"+sg]=v
for arm in list(rows)+[a for a in []]:
    env="ant" if arm.startswith("l2o") else arm.split("_")[0]; v=[succ(f) for f in sorted(glob.glob(f"{H}/{arm}_fd2/{env}_l2_seg/p4[23]/metrics.yaml"))]; rows[arm]["default"]=[x for x in v if x is not None]
for arm,r in sorted(rows.items()):
    f=lambda k: ("%5.1f %s"%(sum(r[k])/len(r[k]),r[k])) if r.get(k) else "  -"
    print("%-36s tight(1s) %-22s default %-22s loose(4s) %-22s"%(arm,f("s1.0"),f("default"),f("s4.0")))
