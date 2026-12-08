import json, glob, os, re, math
H="/scratch/js16012/hjepa_home/results"; succ={}
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p=line.split()
    if len(p)>4 and p[1].endswith("_fd2") and p[2].endswith("_l2_seg"): succ[(p[0],p[1][:-4])]=float(p[3])
for d in glob.glob(H+"/*_fd2"):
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
def z(v):
    m=sum(v)/len(v); s=math.sqrt(sum((x-m)**2 for x in v)/len(v)) or 1.0; return [(x-m)/s for x in v]
for env,name,pre in (("ant","AntMaze",""),("fourroom","FourRoom","fourroom_"),("pusht","Push-T","pusht_"),("cube","Cube","cube_")):
    f=f"{H}/diag/offemp_{env}.json"
    if not os.path.exists(f): print(name,"not done"); continue
    R=json.load(open(f)); rows=[(succ.get((env,k.split('/')[1])),v) for k,v in R.items()]; rows=[(s,v) for s,v in rows if s is not None and s>=15]
    S=[s for s,_ in rows]; g=lambda kind,q:[v[kind][q] for _,v in rows]
    line=f"{name}: n={len(S)}"
    for q in ("emp","spread"):
        line+=f" | {q}: real {sp(S,g('real',q)):+.2f} shuffle {sp(S,g('shuffle',q)):+.2f} x2 {sp(S,g('x2',q)):+.2f} x4 {sp(S,g('x4',q)):+.2f}"
    for kind in ("shuffle","x2"):
        line+=f" | z(E_real)-z(E_{kind}) {sp(S,[a-b for a,b in zip(z(g('real','emp')),z(g(kind,'emp')))]):+.2f}"
    line+=f" | spread ratio shuffle/real {sp(S,[a/b for a,b in zip(g('shuffle','spread'),g('real','spread'))]):+.2f}"
    print(line)
    for arm in ("fixed2","rand_uni","fact_uni_resid"):
        v=[R.get(f"{env}/{pre}l2o_{arm}{ts}") for ts in ("","_ts43","_ts44")]; v=[x for x in v if x]
        if v: print("    %-15s "%arm+" | ".join("%s: E %.2f spread %.2f"%(k,sum(x[k]['emp'] for x in v)/len(v),sum(x[k]['spread'] for x in v)/len(v)) for k in ("real","shuffle","x2","x4")))
