import json, glob, os
H="/scratch/js16012/hjepa_home/results/diag"
def fmt(v):
    v=[x for x in v if x is not None]
    return "-" if not v else "%.2f (%.2f-%.2f)"%(sum(v)/len(v),min(v),max(v))
for env in ("ant","fourroom"):
    R={}
    for tag in ("ns__","n__"):
        for f in sorted(glob.glob(f"{H}/startnoise_{env}_{tag}*.json")):
            d=json.load(open(f)); a=next(iter(d))
            if "N4" in d[a]: R[a]=d[a]
    by={}
    for a,r in R.items(): by.setdefault(r["kind"],[]).append(r)
    print("==",env,{k:len(v) for k,v in by.items()})
    for k in ("plain","control","no_length_loss","length_loss"):
        rs=by.get(k)
        if not rs: continue
        g=lambda sec,key:[r.get(sec,{}).get(key) for r in rs]
        print(" ",k)
        print("   N1 own queue  s=0 %s | 0.5 %s | 1 %s | 2 %s"%tuple(fmt(g("N1",s)) for s in ("0","0.5","1","2")))
        print("   N1 len2 queue s=0 %s | 1 %s | 2 %s"%tuple(fmt(g("N1_len2_queue",s)) for s in ("0","1","2")))
        print("   N2 noise_ws %s | len2 queue %s | between share %s | box_ws %s | len2 box_ws %s | mean shift ws %s"%tuple(fmt(g("N2",s)) for s in ("noise_ws","noise_ws_len2_queue","between_share","box_width_ws","len2_box_width_ws","len2_mean_minus_mean_ws")))
        print("   N3 none %s | P_only %s | P_rest_only %s | R_only %s | R_rest_only %s | both %s | true %s"%tuple(fmt(g("N3",s)) for s in ("none","P_only","P_rest_only","R_only","R_rest_only","both","true")))
        print("   N4 at queue mean: top per qstd %s | per ws %s | abs %s ; at true: per qstd %s | per ws %s | abs %s"%tuple(fmt(g("N4",s)) for s in ("queue_mean_top_qstd","queue_mean_top_ws","queue_mean_top_abs","true_top_qstd","true_top_ws","true_top_abs")))
