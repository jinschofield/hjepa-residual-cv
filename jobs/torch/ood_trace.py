import json,glob,os,re
import numpy as np
H="/scratch/js16012/hjepa_home/results/diag/ambition_l2"; L="/scratch/js16012/H-JEPA_official/logs"
rk=lambda x: np.argsort(np.argsort(x)).astype(float)
def rho(a,b):
    a=np.array(a,float); b=np.array(b,float)
    if len(a)<8 or a.std()==0 or b.std()==0: return float("nan")
    return float(np.corrcoef(rk(a),rk(b))[0,1])
B=json.load(open("/scratch/js16012/hjepa_home/results/diag/bypass.json"))
for env,pre in (("ant",""),("fourroom","fourroom_"),("pusht","pusht_"),("cube","cube_")):
    for arm in ("rand_uni","fact_uni_resid"):
        R=[]
        for ts in ("","_ts43","_ts44"):
            n=f"{pre}l2o_{arm}{ts}"; f=f"{H}/{n}_fd2_p42.jsonl"
            if not os.path.exists(f): continue
            rows=[json.loads(l) for l in open(f)]; rows=[r for r in rows if r.get("l2_actions")]
            eps=[]; cur=[]
            for r in rows:
                if r["steps_taken"]==0 and cur: eps.append(cur); cur=[]
                cur.append(r)
            if cur: eps.append(cur)
            lg=sorted(glob.glob(f"{L}/diagev2_{n}_fd2_*.out"))
            suc=[float(x) for x in re.findall(r"tasks \d+-\d+: success_rate ([0-9.]+)",open(lg[-1]).read())] if lg else []
            S=[r["l2_actions"]["nn_dist_over_queue_nn"] for r in rows]
            imag=[r["planned_final_to_goal"]/max(r["obs_goal_dist"],1e-9) for r in rows]          # imagined distance left, as a share of the current distance
            way=[r["subgoal_to_goal"]/max(r["obs_goal_dist"],1e-9) for r in rows]
            prog=[];Sp=[];prom=[]
            for e in eps:
                for i in range(len(e)-1):
                    prog.append(e[i+1]["obs_goal_dist"]/max(e[i]["obs_goal_dist"],1e-9)); Sp.append(e[i]["l2_actions"]["nn_dist_over_queue_nn"]); prom.append(e[i]["subgoal_to_goal"]/max(e[i]["obs_goal_dist"],1e-9))
            epS=[np.mean([r["l2_actions"]["nn_dist_over_queue_nn"] for r in e]) for e in eps]
            ok=len(suc)==len(eps)
            R.append(dict(n=n,calls=len(rows),eps=len(eps),tasks=len(suc),S=np.median(S),imag=np.median(imag),way=np.median(way),real=np.median(prog) if prog else np.nan,worse=np.mean(np.array(prog)>1) if prog else np.nan,
                r_S_imag=rho(S,imag),r_S_prog=rho(Sp,prog),r_S_gap=rho(Sp,np.array(prog)-np.array(prom)) if prog else np.nan,
                S_ok=np.mean([s for s,k in zip(epS,suc) if k>0]) if ok and any(k>0 for k in suc) else np.nan, S_fail=np.mean([s for s,k in zip(epS,suc) if k==0]) if ok and any(k==0 for k in suc) else np.nan, r_S_succ=rho(epS,suc) if ok else np.nan))
        if not R: continue
        m=lambda k: np.nanmean([r[k] for r in R])
        print(f"{env:9s}{arm:15s} runs {len(R)} eps/tasks {R[0]['eps']}/{R[0]['tasks']} | S {m('S'):.0f} | imagined distance left after the plan {m('imag'):.2f} of current | waypoint leaves {m('way'):.2f} | real distance at next call {m('real'):.2f} of current (worse in {m('worse'):.0%} of steps)")
        print(f"{'':24s} corr S~imagined left {m('r_S_imag'):+.2f} | S~real distance next {m('r_S_prog'):+.2f} | S~(real - promised) {m('r_S_gap'):+.2f} | episode mean S: success {m('S_ok'):.1f} vs fail {m('S_fail'):.1f}, corr with success {m('r_S_succ'):+.2f}")
print("--- from the landscape diagnostic: does the search find actions the model rates better than the real action?")
for env,pre in (("ant",""),("fourroom","fourroom_"),("pusht","pusht_"),("cube","cube_")):
    for arm in ("fixed2","rand_uni"):
        v=[B.get(f"{env}/{pre}l2o_{arm}{ts}") for ts in ("","_ts43","_ts44")]; v=[x for x in v if x]
        if v: print(f"{env:9s}{arm:10s} cost at real action {np.mean([x['landscape']['true']['median'] for x in v]):.3f} | best cost on grid {np.mean([x['landscape']['best']['median'] for x in v]):.3f} | best is {np.mean([x['landscape']['argmin_dist']['median'] for x in v]):.2f} from the real action | two-step: share of searches ending below the real actions' cost {np.mean([x['descent2']['share_below_true_latents'] for x in v]):.2f}, their midpoint is {np.mean([x['descent2']['midpoint_dist_to_true_mid_rel'] for x in v]):.2f} of a move from the true midpoint")
