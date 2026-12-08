import json,re,numpy as np
from collections import defaultdict
d=json.load(open("/scratch/js16012/hjepa_home/results/diag/bypass.json"))
succ={}
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p=line.split()
    if len(p)>4 and p[2].endswith("_l2_seg") and p[1].endswith("_fd2"): succ[(p[0],p[1][:-4])]=float(p[3])
print(len(d),"models measured")
by=defaultdict(list)
for k,r in d.items():
    e,a=k.split("/"); s=succ.get((e,a))
    if s is None or "fixed1" in a or "fixed3" in a: continue
    by[e].append((a,s,r["jac_sv_mean"][-1],r["jac_sv_mean"][-2],r["jac_cond"],r["landscape"]["basin"]["mean"],r["jac_subspace_agreement"],r["factored"]))
def sp(x,y):
    rx=np.argsort(np.argsort(x)); ry=np.argsort(np.argsort(y)); return float(np.corrcoef(rx,ry)[0,1])
for e,v in by.items():
    v=[t for t in v if t[1]>=10]; s=np.array([t[1] for t in v])
    if len(v)<5: continue
    print(f"\n{e}: n={len(v)} (success>=10)  Spearman with success: weakest sv {sp([t[2] for t in v],s):+.2f}  third sv {sp([t[3] for t in v],s):+.2f}  cond {sp([t[4] for t in v],s):+.2f}  basin {sp([t[5] for t in v],s):+.2f}  subspace {sp([t[6] for t in v],s):+.2f}")
    pl=[t for t in v if not t[7]]
    if len(pl)>4:
        s2=np.array([t[1] for t in pl]); print(f"   plain only n={len(pl)}: weakest sv {sp([t[2] for t in pl],s2):+.2f}  third sv {sp([t[3] for t in pl],s2):+.2f}  cond {sp([t[4] for t in pl],s2):+.2f}  basin {sp([t[5] for t in pl],s2):+.2f}")
    for t in sorted(v,key=lambda t:-t[1])[:40]: print("   %-34s succ %5.1f  sv4 %5.2f sv3 %5.2f cond %7.1f basin %.3f %s"%(t[0][-34:],t[1],t[2],t[3],t[4],t[5],"BYPASS" if t[7] else ""))
