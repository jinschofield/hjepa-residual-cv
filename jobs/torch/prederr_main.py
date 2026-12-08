import json, glob, os, re, math
I="/scratch/js16012/tmp/info"; succ={}
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p=line.split()
    if len(p)>4 and p[1].endswith("_fd2") and p[2].endswith("_l2_seg"): succ[(p[0],p[1][:-4])]=float(p[3])
for d in glob.glob("/scratch/js16012/hjepa_home/results/*_fd2"):
    n=os.path.basename(d)[:-4]; env="ant" if n.startswith("l2o") else n.split("_")[0]
    v=[float(m.group(1)) for f in glob.glob(f"{d}/{env}_l2_seg/p4*/metrics.yaml") for m in [re.search(r"success_rate:\s*([0-9.]+)",open(f).read())] if m]
    if v and (env,n) not in succ: succ[(env,n)]=sum(v)/len(v)
def rank(x):
    o=sorted(range(len(x)),key=lambda i:x[i]); r=[0]*len(x)
    for k,i in enumerate(o): r[i]=k
    return r
def sp(a,b):
    ra,rb=rank(a),rank(b); n=len(a); ma,mb=sum(ra)/n,sum(rb)/n
    d=math.sqrt(sum((x-ma)**2 for x in ra)*sum((y-mb)**2 for y in rb)); return sum((x-ma)*(y-mb) for x,y in zip(ra,rb))/d if d else float("nan")
one=json.load(open(glob.glob(f"{I}/ant__l2o_rand_uni_fd2.json")[0])); print("keys:", [k for k in one if "pred" in k or "err" in k or "mse" in k or "msq" in k][:12])
for env,name in (("ant","AntMaze"),("fourroom","FourRoom"),("pusht","Push-T"),("cube","Cube")):
    rows=[]
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm=os.path.basename(f).split("__")[1][:-9]; r=json.load(open(f)); s=succ.get((env,arm))
        if s is None or s<15 or "nmse1" not in r: continue
        if not re.search(r"l2o_(fixed2|rand_uni|rand_short|rand_long|fact_uni_resid|fact_fixed2_resid)(_ts4[34])?$", arm): continue
        rows.append((r["nmse1"],s,arm))
    S=[x[1] for x in rows]; P=[x[0] for x in rows]
    best=None
    for i in range(len(rows)):
        for j in range(i+1,len(rows)):
            a,b=rows[i],rows[j]
            if abs(a[0]-b[0])/max(abs(a[0]),abs(b[0]))<0.05:
                g=abs(a[1]-b[1])
                if best is None or g>best[0]: best=(g,a,b)
    print(f"{name}: n={len(rows)} rho(predictive fit, success) {sp(P,S):+.2f} | fit range {min(P):.3f}..{max(P):.3f} | closest-fit pair with largest gap: {best[1][2]} fit {best[1][0]:.4f} success {best[1][1]:.1f} vs {best[2][2]} fit {best[2][0]:.4f} success {best[2][1]:.1f}")
