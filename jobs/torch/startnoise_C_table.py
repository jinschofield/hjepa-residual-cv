import json, glob
H="/scratch/js16012/hjepa_home/results/diag"
def fmt(v):
    v=[x for x in v if x is not None]
    return "-" if not v else "%.2f (%.2f-%.2f)"%(sum(v)/len(v),min(v),max(v))
for env in ("ant","fourroom"):
    R={}
    for tag in ("s__","l__"):
        for f in sorted(glob.glob(f"{H}/startnoise_{env}_{tag}*.json")):
            d=json.load(open(f)); a=next(iter(d))
            if isinstance(d[a].get("C"),dict) and d[a].get("complete")=="NC": R[a]=d[a]
    by={}
    for a,r in R.items(): by.setdefault(r["kind"],[]).append(r)
    print("==",env,{k:len(v) for k,v in by.items()})
    for k,rs in by.items():
        names=[]
        for r in rs:
            for n in r["C"]:
                if n not in names: names.append(n)
        for n in names:
            g=lambda key:[r["C"].get(n,{}).get(key) for r in rs]
            print("  %-12s %-5s noise_ws %s | shift_ws %s | box_ws %s | start_step_all %s | start_step(best) %s | found %s | start_left %s | left %s | arrive %s"%(k,n,fmt(g("noise_ws")),fmt(g("mean_shift_ws")),fmt(g("box_width_ws")),fmt(g("start_step_all")),fmt(g("start_step")),fmt(g("found_step")),fmt(g("start_left")),fmt(g("left")),fmt(g("arrive"))))
        if k!="length_loss": print("   C2 multiplier:", [r["C"].get("C2",{}).get("mult") for r in rs], "ref:", [r.get("ref") for r in rs])
