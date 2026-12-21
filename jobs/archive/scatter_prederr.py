import json,glob,os,re
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter
H="/scratch/js16012/hjepa_home/results"; I="/scratch/js16012/tmp/info"; succ={}
for line in open("/scratch/js16012/tmp/all_results.txt"):
    p=line.split()
    if len(p)>4 and p[1].endswith("_fd2") and p[2].endswith("_l2_seg"): succ[(p[0],p[1][:-4])]=float(p[3])
for d in glob.glob(H+"/*_fd2"):
    n=os.path.basename(d)[:-4]; env="ant" if n.startswith("l2o") else n.split("_")[0]
    v=[float(m.group(1)) for f in glob.glob(f"{d}/{env}_l2_seg/p4*/metrics.yaml") for m in [re.search(r"success_rate:\s*([0-9.]+)",open(f).read())] if m]
    if v and (env,n) not in succ: succ[(env,n)]=sum(v)/len(v)
rk=lambda x: np.argsort(np.argsort(x)).astype(float)
BG="#F6F4EF"; INK="#14213D"; MUT="#5A6680"; BLUE="#2B5FA8"; GREEN="#1E7B3A"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":15,"axes.edgecolor":"#B8B2A4","axes.labelcolor":MUT,"xtick.color":MUT,"ytick.color":MUT})
fig,axs=plt.subplots(1,4,figsize=(16.64,4.7),facecolor=BG)
MK={"fixed2":("s","Fixed stride"),"rand_uni":("^","Variable length"),"fact_uni_resid":("D","Variable, residual")}
TICKS={"ant":[0.05,0.1],"fourroom":[0.005,0.01,0.03],"pusht":[0.01,0.03,0.06],"cube":[0.02,0.05,0.15]}
for ax,(env,name,pre) in zip(axs,(("ant","AntMaze",""),("fourroom","FourRoom","fourroom_"),("pusht","Push-T","pusht_"),("cube","Cube","cube_"))):
    X=[];Y=[]
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm=os.path.basename(f).split("__")[1][:-9]; r=json.load(open(f)); s=succ.get((env,arm))
        if s is None or s<15 or "nmse1" not in r: continue
        X.append(r["nmse1"]);Y.append(s)
    X=np.array(X);Y=np.array(Y); rho=float(np.corrcoef(rk(X),rk(Y))[0,1]); r2=float(np.corrcoef(np.log(X),Y)[0,1]**2)
    ax.set_facecolor(BG); ax.scatter(X,Y,s=46,color=BLUE,alpha=0.45,linewidths=0,zorder=2)
    for arm,(mk,lab) in MK.items():
        xs=[];ys=[]
        for ts in ("","_ts43","_ts44"):
            n=f"{pre}l2o_{arm}{ts}"; g=f"{I}/{env}__{n}_fd2.json"
            if os.path.exists(g) and (env,n) in succ: xs.append(json.load(open(g))["nmse1"]); ys.append(succ[(env,n)])
        ax.scatter([np.mean(xs)],[np.mean(ys)],s=190,marker=mk,color=GREEN,edgecolors=BG,linewidths=2,zorder=4,label=lab)
    ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator(TICKS[env])); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:("%g"%v))); ax.xaxis.set_minor_formatter(NullFormatter()); ax.tick_params(axis="x",which="minor",length=0)
    ax.set_title("%s   "%name,color=INK,fontsize=19,fontweight="bold",loc="left",pad=10)
    ax.set_title("R² = %.2f"%r2,color=BLUE,fontsize=16,fontweight="bold",loc="right",pad=10)
    ax.grid(True,color="#DDD8CB",linewidth=1,zorder=0); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.set_xlabel("prediction error ε   (ρ = %+.2f, n = %d)"%(rho,len(X)),fontsize=14)
axs[0].set_ylabel("planning success")
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=3,frameon=False,fontsize=15,labelcolor=GREEN,bbox_to_anchor=(0.5,-0.01),handletextpad=0.2,columnspacing=2.0)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig("/tmp/claude-4775527/-home-js16012-projects-invariance-aware-bonus-experiments/bf610189-b00a-4d65-aade-50fd8055a75f/scratchpad/hjepa_deck/eq/scatter_prederr.png",dpi=200,facecolor=BG); print("saved")
