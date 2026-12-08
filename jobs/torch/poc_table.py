import glob,re,os,collections
H="/scratch/js16012/hjepa_home/results"
def sr(d,seeds="p4*"):
    v=[]
    for f in sorted(glob.glob(f"{d}/{seeds}/metrics.yaml")):
        m=re.search(r"success_rate:\s*([0-9.]+)",open(f).read())
        if m: v.append(float(m.group(1)))
    return v
for env,pre in (("ant",""),("fourroom","fourroom_"),("pusht","pusht_"),("cube","cube_")):
    for arm in ("fact_uni_resid","fixed2"):
        T=f"{H}/{pre}l2o_{arm}_fd2"; base=sr(f"{T}/{env}_l2_seg"); b42=sr(f"{T}/{env}_l2_seg","p42"); row=[]
        for w in ("0.1","1","10","3","30","300"):
            v=sr(f"{T}/{env}_l2_seg_oc{w}"); row.append(f"w{w}: "+("%.0f"%v[0] if v else "-"))
        print("%-9s %-15s no cost: seed42/p42 %s, mean of planner seeds %s | %s"%(env,arm,("%.0f"%b42[0] if b42 else "-"),("%.1f"%(sum(base)/len(base)) if base else "-"),"  ".join(row)))
