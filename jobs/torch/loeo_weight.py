# Nov 27. Rule fixed BEFORE running: score = bE(env) * z(E) + bO * z(O).
#   bE(env) = alpha + gamma * a(env), a = share of the state change set by the action alone on the fixed-stride model (bypass.json).
#   bO = the mean of the standardized O weights of the training environments (the stable half).
# Test: leave one environment out. alpha, gamma and bO come from the other three; the held-out environment's models are only scored.
import json,glob,os,re,numpy as np
exec(open("weight_r2.py").read().split("z=lambda")[0])
z=lambda v:(np.asarray(v,float)-np.mean(v))/(np.std(v) or 1)
I="/scratch/js16012/tmp/info"; B=json.load(open("/scratch/js16012/hjepa_home/results/diag/bypass.json")); D={}
for env,name in (("ant","AntMaze"),("fourroom","FourRoom"),("pusht","Push-T"),("cube","Cube")):
    S=[];E=[];O=[]
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm=os.path.basename(f).split("__")[1][:-9]; r=json.load(open(f)); a=A.get(f"{env}/{arm}"); s=succ.get((env,arm))
        if s is None or s<15 or a is None or "mi_inv_pred" not in r: continue
        S.append(s);E.append(r["mi_inv_pred"]);O.append(a["disp_x4_median"])
    zS,zE,zO=z(S),z(E),z(O); X=np.column_stack([zE,zO]); b,*_=np.linalg.lstsq(X,zS,rcond=None)
    D[name]=dict(zS=zS,zE=zE,zO=zO,b=b,a=B[f"{env}/{'' if env=='ant' else env+'_'}l2o_fixed2"]["var_share_action_only"])
r=lambda x,y: float(np.corrcoef(x,y)[0,1])
print("standardized weights and attribute:",{n:(round(d["b"][0],2),round(d["b"][1],2),round(d["a"],3)) for n,d in D.items()})
for h in D:
    tr=[n for n in D if n!=h]; a=np.array([D[n]["a"] for n in tr]); bE=np.array([D[n]["b"][0] for n in tr]); g,al=np.polyfit(a,bE,1); bO=np.mean([D[n]["b"][1] for n in tr])
    d=D[h]; pe=al+g*d["a"]; sc=pe*d["zE"]+bO*d["zO"]; r_rule=r(sc,d["zS"]); r_eq=r(d["zE"]-d["zO"],d["zS"]); r_E=r(d["zE"],d["zS"]); r_O=r(-d["zO"],d["zS"])
    sg=lambda x: f"{x:+.2f} (R2 {x*x:.2f}{'' if x>0 else ', WRONG SIGN'})"
    print(f"held out {h}: predicted weight on E {pe:+.2f} (its own fit {d['b'][0]:+.2f}), weight on O {bO:+.2f} (own {d['b'][1]:+.2f}) | r with success: rule {sg(r_rule)} | equal weights {sg(r_eq)} | -O alone {sg(r_O)} | E alone {r_E:+.2f}")
rk=lambda x: np.argsort(np.argsort(x)).astype(float)
print("RULE SCORE per held-out environment")
for h in D:
    tr=[n for n in D if n!=h]; a=np.array([D[n]["a"] for n in tr]); bE=np.array([D[n]["b"][0] for n in tr]); g,al=np.polyfit(a,bE,1); bO=np.mean([D[n]["b"][1] for n in tr])
    d=D[h]; pe=al+g*d["a"]; sc=pe*d["zE"]+bO*d["zO"]
    print(f"   {h} n={len(sc)}: w {pe:+.2f} c {bO:+.2f} | rho {r(rk(sc),rk(d['zS'])):+.2f} r {r(sc,d['zS']):+.2f} R2 {r(sc,d['zS'])**2:.2f}")
