import json, numpy as np, collections
C=json.load(open("/scratch/js16012/hjepa_home/results/diag/consist.json")); S={}
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p=line.split()
    if len(p)>4 and p[2].endswith("_l2_seg") and p[1].endswith("_fd2"): S[(p[0],p[1][:-4])]=float(p[3])
import glob,re,os
for d in glob.glob("/scratch/js16012/hjepa_home/results/*_fd2"):
    n=os.path.basename(d)[:-4]; env="ant" if n.startswith("l2o") else n.split("_")[0]
    v=[float(re.search(r"success_rate:\s*([0-9.]+)",open(f).read()).group(1)) for f in glob.glob(f"{d}/{env}_l2_seg/p4*/metrics.yaml")]
    if v and (env,n) not in S: S[(env,n)]=sum(v)/len(v)
sp=lambda x,y: float(np.corrcoef(np.argsort(np.argsort(x)),np.argsort(np.argsort(y)))[0,1])
by=collections.defaultdict(list)
for k,r in C.items():
    e,a=k.split("/"); s=S.get((e,a))
    if s is not None: by[e].append((s,r["incons_2_vs_11"],r["incons_3_vs_111"],r["err_111"]/max(r["err_long3"],1e-9),r["err_long2"],r["factored"]))
for e,v in by.items():
    s=[t[0] for t in v]; print(f"{e}: n={len(v)}  Spearman(success, .): inconsistency 2v1+1 {sp(s,[t[1] for t in v]):+.2f}   3v1+1+1 {sp(s,[t[2] for t in v]):+.2f}   chain-error/direct-error {sp(s,[t[3] for t in v]):+.2f}   one-step error {sp(s,[t[4] for t in v]):+.2f}")
