import json,glob,os,re,numpy as np
exec(open("weight_r2.py").read().split("z=lambda")[0])
I="/scratch/js16012/tmp/info"; B=json.load(open("/scratch/js16012/hjepa_home/results/diag/bypass.json"))
rk=lambda x: np.argsort(np.argsort(x)).astype(float); r=lambda a,b: float(np.corrcoef(a,b)[0,1])
for env,name in (("ant","AntMaze"),("fourroom","FourRoom"),("pusht","Push-T"),("cube","Cube")):
    S=[];E=[];K=[]
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm=os.path.basename(f).split("__")[1][:-9]; q=json.load(open(f)); b=B.get(f"{env}/{arm}"); s=succ.get((env,arm))
        if b is None or "mi_inv_pred" not in q or "jac_cond" not in b: continue
        S.append(s);E.append(q["mi_inv_pred"]);K.append(b["jac_cond"])
    S=np.array([np.nan if s is None else s for s in S],float);E=np.array(E);K=np.array(K); m=~np.isnan(S)&(S>=15)
    print(f"{name} masked n={m.sum()}: E vs -kappa rho {r(rk(E[m]),rk(-K[m])):+.2f} R2 {r(E[m],-K[m])**2:.2f} r {r(E[m],-K[m]):+.2f} ; -logk R2 {r(E[m],-np.log(K[m]))**2:.2f}")
    print(f"{name}: E vs -kappa n={len(E)} rho {r(rk(E),rk(-K)):+.2f} R2 {r(E,-K)**2:.2f} (r {r(E,-K):+.2f}); with -log kappa R2 {r(E,-np.log(K))**2:.2f} (r {r(E,-np.log(K)):+.2f}) | -kappa vs success n={m.sum()} rho {r(rk(S[m]),rk(-K[m])):+.2f} R2 {r(S[m],-K[m])**2:.2f} (r {r(S[m],-K[m]):+.2f}); -log kappa R2 {r(S[m],-np.log(K[m]))**2:.2f} (r {r(S[m],-np.log(K[m])):+.2f}) | all-success n={(~np.isnan(S)).sum()} rho {r(rk(S[~np.isnan(S)]),rk(-K[~np.isnan(S)])):+.2f}")
