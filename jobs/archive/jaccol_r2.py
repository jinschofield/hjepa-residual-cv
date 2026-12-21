import json,glob,os,re,numpy as np
exec(open("weight_r2.py").read().split("z=lambda")[0])
I="/scratch/js16012/tmp/info"; D="/scratch/js16012/hjepa_home/results/diag/"
rk=lambda x: np.argsort(np.argsort(x)).astype(float); r=lambda a,b: float(np.corrcoef(a,b)[0,1])
for env,pre,name in (("ant","","AntMaze"),("fourroom","fourroom_","FourRoom"),("pusht","pusht_","Push-T"),("cube","cube_","Cube")):
    J=json.load(open(D+f"jaccol_{env}.json")); S=[];E=[];C=[];K=[];A=[]
    for k,v in J.items():
        arm=k.split("/")[1]; s=succ.get((env,arm)); f=f"{I}/{env}__{arm}_fd2.json"
        if s is None or s<15 or not os.path.exists(f): continue
        q=json.load(open(f))
        if "mi_inv_pred" not in q: continue
        S.append(s);E.append(q["mi_inv_pred"]);C.append(v["col_ratio_median"]);K.append(v["sv_ratio_median"]);A.append(v["weakest_dir_axis_alignment"])
    S,E,C,K,A=map(np.array,(S,E,C,K,A)); f=lambda a,b: f"rho {r(rk(a),rk(b)):+.2f} R2 {r(a,b)**2:.2f}"
    fx=[J.get(f"{env}/{pre}l2o_fixed2{s}") for s in ("","_ts43","_ts44")]; fx=[x for x in fx if x]; vr=[J.get(f"{env}/{pre}l2o_rand_uni{s}") for s in ("","_ts43","_ts44")]; vr=[x for x in vr if x]
    m=lambda L,k: np.mean([x[k] for x in L],0) if L else None
    print(f"{name} n={len(S)} | E vs per-dim evenness: {f(E,-C)} (log: R2 {r(E,-np.log(C))**2:.2f}) | per-dim evenness vs success: {f(-C,S)} (log R2 {r(-np.log(C),S)**2:.2f}, r {r(-np.log(C),S):+.2f}) | per-direction: E {f(E,-K)}; success {f(-K,S)} | corr(per-dim, per-dir) {r(rk(C),rk(K)):+.2f}")
    print(f"    fixed (n={len(fx)}): per-dim effects sorted {np.round(m(fx,'col_sorted_mean'),1)}, ratio {m(fx,'col_ratio_median'):.1f}; directions {np.round(m(fx,'sv_mean'),1)}, ratio {m(fx,'sv_ratio_median'):.0f}; weakest-direction alignment {m(fx,'weakest_dir_axis_alignment'):.2f}")
    print(f"    variable (n={len(vr)}): per-dim effects sorted {np.round(m(vr,'col_sorted_mean'),1)}, ratio {m(vr,'col_ratio_median'):.1f}; directions ratio {m(vr,'sv_ratio_median'):.0f}; alignment {m(vr,'weakest_dir_axis_alignment'):.2f}")
