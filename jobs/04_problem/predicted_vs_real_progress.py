#!/usr/bin/env python3
"""predicted_vs_real_progress.py : for every AntMaze task, compare the progress that a plan of the plain top level predicts with the progress that the agent makes.

Source: results/diag/ambition_l2/l2o_fixed2_fd2_p42.jsonl (the planner log of the plain model, training seed 42, planner seed 42, 50 tasks). One row is one planning
call. An episode has 35 rows: 31 calls in which the top level plans (steps 0, 10, ..., 300) and 4 calls in which only level 1 plans (steps 310, 330, 340, 345).
  obs_goal_dist          distance in latent space from the real state at the call to the goal (the "latent gap")
  planned_final_to_goal  distance in latent space from the last imagined state of the plan to the goal
Per plan:  predicted share = 1 - planned_final_to_goal / obs_goal_dist   (the share of the latent gap that the plan predicts to close)
Per task:  median of the predicted share over its 31 plans, and the real share = 1 - (latent gap at step 345) / (latent gap at step 0).
Success per task: the log run itself (ambition_l2/l2o_fixed2_fd2_p42_eval), the standard run of plain and the standard run of residual (planner seed 42)."""
# Run from the repository root: /scratch/js16012/envs/hjepa/bin/python jobs/04_problem/predicted_vs_real_progress.py [out.json]
# The script reads one JSONL file and three metrics.yaml files. Without the argument it prints the categories and writes no file.
# The stored result is the file next to this script. It was written with the argument jobs/04_problem/predicted_vs_real_progress.json. Category B (all tasks that plain fails in the log run) is the one that the report states.
import json, sys, yaml, numpy as np
D = "/scratch/js16012/hjepa_home/results/diag/ambition_l2/"; R = "/scratch/js16012/hjepa_home/results/"
rows = [json.loads(l) for l in open(D + "l2o_fixed2_fd2_p42.jsonl")]
assert len(rows) == 1750
seg = [rows[i * 35:(i + 1) * 35] for i in range(50)]
assert all(s[0]["steps_taken"] == 0 and s[-1]["steps_taken"] == 345 and sum("planned_final_to_goal" in r for r in s) == 31 for s in seg)
sl = yaml.safe_load(open(D + "l2o_fixed2_fd2_p42_eval/metrics.yaml"))["episode_successes"]
ss = yaml.safe_load(open(R + "l2o_fixed2_fd2/ant_l2_seg/p42/metrics.yaml"))["episode_successes"]
sr = yaml.safe_load(open(R + "l2o_fact_fixed2_resid_fd2/ant_l2_seg/p42/metrics.yaml"))["episode_successes"]
T = []
for i, s in enumerate(seg):
    top = [r for r in s if "planned_final_to_goal" in r]
    pred = np.array([1 - r["planned_final_to_goal"] / r["obs_goal_dist"] for r in top])
    og = np.array([r["obs_goal_dist"] for r in s])
    T.append({"task": i, "plain_log": bool(sl[i]), "plain_std": bool(ss[i]), "resid": bool(sr[i]), "pred_median": float(np.median(pred)), "pred_first": float(pred[0]),
              "pred_mean": float(pred.mean()), "real_total": float(1 - og[-1] / og[0]), "real_best": float(1 - og.min() / og[0]), "pred_all": pred.tolist()})
def show(name, sel):
    X = [t for t in T if sel(t)]
    if not X: print(name, ": no task"); return None
    pm = np.array([t["pred_median"] for t in X]); rt = np.array([t["real_total"] for t in X]); pooled = np.concatenate([t["pred_all"] for t in X])
    out = {"name": name, "n_tasks": len(X), "tasks": [t["task"] for t in X], "pred_median_over_tasks": float(np.median(pm)), "pred_range": [float(pm.min()), float(pm.max())],
           "pred_pooled_median": float(np.median(pooled)), "n_plans": int(len(pooled)), "real_total_median": float(np.median(rt)), "real_total_range": [float(rt.min()), float(rt.max())],
           "real_total_mean": float(rt.mean()), "n_real_below_one_plan": int(sum(t["real_total"] <= t["pred_median"] for t in X)), "n_real_negative": int(sum(t["real_total"] < 0 for t in X)),
           "n_real_below_twice_one_plan": int(sum(t["real_total"] <= 2 * t["pred_median"] for t in X))}
    print("%s: %d tasks %s" % (name, len(X), out["tasks"]))
    print("   predicted share per plan: median over the per-task medians %.3f (range %.3f to %.3f); median over the %d pooled plans %.3f" % (out["pred_median_over_tasks"], pm.min(), pm.max(), len(pooled), out["pred_pooled_median"]))
    print("   real share over the episode: median over tasks %.3f, mean %.3f (range %.3f to %.3f); tasks where the whole episode closes no more than one plan predicts: %d of %d; no more than two plans: %d; gap larger at the end than at the start: %d" % (
        out["real_total_median"], out["real_total_mean"], rt.min(), rt.max(), out["n_real_below_one_plan"], len(X), out["n_real_below_twice_one_plan"], out["n_real_negative"]))
    return out
res = {}
res["A"] = show("A. plain fails in both runs with planner seed 42 and residual solves", lambda t: not t["plain_log"] and not t["plain_std"] and t["resid"])
res["A2"] = show("A2. plain fails in the log run and residual solves", lambda t: not t["plain_log"] and t["resid"])
res["B"] = show("B. plain fails in the log run", lambda t: not t["plain_log"])
res["B2"] = show("B2. plain fails in both runs with planner seed 42", lambda t: not t["plain_log"] and not t["plain_std"])
res["C"] = show("C. plain solves in the log run", lambda t: t["plain_log"])
res["ALL"] = show("ALL. all 50 tasks", lambda t: True)
t30 = T[30]; print("task 30: predicted share per plan, median %.3f, first plan %.3f; real share over the episode %.3f; solved by plain in the log run %s, in the standard run %s; by residual %s" % (t30["pred_median"], t30["pred_first"], t30["real_total"], t30["plain_log"], t30["plain_std"], t30["resid"]))
if len(sys.argv) > 1:
    json.dump({"source": D + "l2o_fixed2_fd2_p42.jsonl", "definition": __doc__, "categories": res, "per_task": [{k: v for k, v in t.items() if k != "pred_all"} for t in T]}, open(sys.argv[1], "w"), indent=1); print("wrote", sys.argv[1])
