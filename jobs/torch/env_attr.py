import json,glob,os,re,numpy as np
exec(open("weight_r2.py").read().split("z=lambda")[0])
I="/scratch/js16012/tmp/info"; B=json.load(open("/scratch/js16012/hjepa_home/results/diag/bypass.json"))
for env,name in (("ant","AntMaze"),("fourroom","FourRoom"),("pusht","Push-T"),("cube","Cube")):
    S=[];E=[];O=[];O1=[]
    for f in glob.glob(f"{I}/{env}__*l2o_*_fd2.json"):
        arm=os.path.basename(f).split("__")[1][:-9]; r=json.load(open(f)); a=A.get(f"{env}/{arm}"); s=succ.get((env,arm))
        if s is None or s<15 or a is None or "mi_inv_pred" not in r: continue
        S.append(s);E.append(r["mi_inv_pred"]);O.append(a["disp_x4_median"]);O1.append(a["disp_on_median"])
    b=B.get(f"{env}/{'' if env=='ant' else env+'_'}l2o_fixed2",{})
    print(f"{name}: mean O(4) {np.mean(O):.2f} sd {np.std(O):.2f} | mean O(1) {np.mean(O1):.2f} | mean E {np.mean(E):.2f} sd {np.std(E):.2f} | success sd {np.std(S):.1f} | fixed-stride: action-only share {b.get('var_share_action_only')}, state-only {b.get('var_share_state_only')}, interaction {b.get('var_share_interaction')}, linear R2 {b.get('linear_in_action_r2')}")
