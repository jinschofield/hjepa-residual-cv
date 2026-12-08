import glob,re,os
H="/scratch/js16012/hjepa_home/results"
def one(f):
    m=re.search(r"success_rate:\s*([0-9.]+)",open(f).read()); return float(m.group(1)) if m else None
for env,pre in (("cube","cube_"),("ant",""),("fourroom","fourroom_"),("pusht","pusht_")):
    for arm in ("fixed2","fact_uni_resid"):
        ws=sorted({float(os.path.basename(d).split("_oc")[1]) for d in glob.glob(f"{H}/{pre}l2o_{arm}*_fd2/{env}_l2_seg_oc*")})
        if not ws: continue
        print(f"{env} {arm}")
        for w in [None]+ws:
            cells=[]; allv=[]
            for ts in ("","_ts43","_ts44"):
                tag=f"{env}_l2_seg" if w is None else f"{env}_l2_seg_oc{w:g}"
                v=[one(f) for f in sorted(glob.glob(f"{H}/{pre}l2o_{arm}{ts}_fd2/{tag}/p4*/metrics.yaml"))]; v=[x for x in v if x is not None]; allv+=v
                cells.append("%.1f(%d)"%(sum(v)/len(v),len(v)) if v else "-")
            print("   weight %-6s %s | mean %s"%("none" if w is None else "%g"%w," ".join("%-9s"%c for c in cells),"%.1f"%(sum(allv)/len(allv)) if allv else "-"))
