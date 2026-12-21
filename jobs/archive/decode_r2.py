import json,glob,os,re,numpy as np
exec(open("weight_r2.py").read().split("z=lambda")[0])
I="/scratch/js16012/tmp/info"; rk=lambda x: np.argsort(np.argsort(x)).astype(float); r=lambda a,b: float(np.corrcoef(a,b)[0,1])
for env,name in (("ant","AntMaze"),("fourroom","FourRoom"),("pusht","Push-T"),("cube","Cube")):
    S=[];E=[];T=[]
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm=os.path.basename(f).split("__")[1][:-9]; q=json.load(open(f)); s=succ.get((env,arm))
        if s is None or s<15 or "mi_inv_pred" not in q or "mi_inv_true" not in q: continue
        S.append(s);E.append(q["mi_inv_pred"]);T.append(q["mi_inv_true"])
    S,E,T=map(np.array,(S,E,T)); f=lambda a,b: f"rho {r(rk(a),rk(b)):+.2f} R2 {r(a,b)**2:.2f} (r {r(a,b):+.2f})"
    print(f"{name} n={len(S)} | E vs real-pair decodability: {f(E,T)} | real-pair decodability vs success: {f(T,S)} | E vs success: {f(E,S)} | means E {E.mean():.2f} T {T.mean():.2f}")
