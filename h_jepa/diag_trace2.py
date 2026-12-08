"""Compositionality step 2 from the planning traces (HJEPA_DIAG jsonl, per call): is a macro-action proposed far from the training queue
realised less?  Per arm: for consecutive calls within an episode, pair the chosen level-2 action's distance from the queue mean (in queue
std units, 'dist_to_mean_over_std') and its ambition ('subgoal_from_obs') with the realisation of that waypoint at the next call
('realised_prev_subgoal_dist', lower = closer).  Reports the realised fraction 1 - realised/ambition overall and binned by queue distance
and by ambition, and Spearman correlations.  usage: diag_trace2.py ENV ARM [ARM ...]  (reads results/diag/ambition_l2/<ARM>_p42.jsonl)"""
import json, os, sys, numpy as np
H = os.environ["HJEPA_HOME"]; env, arms = sys.argv[1], sys.argv[2:]; out = f"{H}/results/diag/trace2.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
def spearman(a, b):
    a, b = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(a, b)[0, 1])
for arm in arms:
    p = f"{H}/results/diag/ambition_l2/{arm}_p42.jsonl"
    if not os.path.exists(p): print("missing", p); continue
    rows = [json.loads(l) for l in open(p)]; eps, cur = [], []
    for r_ in rows:
        if r_["steps_taken"] == 0 and cur: eps.append(cur); cur = []
        cur.append(r_)
    if cur: eps.append(cur)
    q, amb, real, prog = [], [], [], []
    for e in eps:
        for a, b in zip(e[:-1], e[1:]):
            if "subgoal_from_obs" not in a or b.get("realised_prev_subgoal_dist") is None or "l2_actions" not in a or "dist_to_mean_over_std" not in a["l2_actions"]: continue
            q.append(a["l2_actions"]["dist_to_mean_over_std"]); amb.append(a["subgoal_from_obs"]); real.append(b["realised_prev_subgoal_dist"]); prog.append(a["obs_goal_dist"] - b["obs_goal_dist"])
    q, amb, real, prog = map(np.array, (q, amb, real, prog)); frac = 1 - real / np.maximum(amb, 1e-8)
    res = {"env": env, "pairs": int(len(q)), "episodes": len(eps), "mean_queue_dist": float(q.mean()), "mean_ambition": float(amb.mean()), "mean_realised": float(real.mean()), "realised_fraction": float(np.median(frac)),
           "spearman_queue_dist_vs_realised_fraction": spearman(q, frac), "spearman_ambition_vs_realised_fraction": spearman(amb, frac), "spearman_queue_dist_vs_progress": spearman(q, prog), "spearman_ambition_vs_progress": spearman(amb, prog)}
    for name, x in (("queue_dist", q), ("ambition", amb)):
        qs = np.quantile(x, [0, 0.25, 0.5, 0.75, 1.0]); res[f"bins_{name}_edges"] = [float(v) for v in qs]
        res[f"bins_{name}_realised_fraction"] = [float(np.median(frac[(x >= qs[i]) & (x <= qs[i + 1])])) for i in range(4)]
        res[f"bins_{name}_progress"] = [float(np.mean(prog[(x >= qs[i]) & (x <= qs[i + 1])])) for i in range(4)]
    rep[f"{env}/{arm}"] = res; print(arm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if not k.startswith("bins")}, flush=True); print("   realised fraction by queue-distance quartile:", [round(v, 2) for v in res["bins_queue_dist_realised_fraction"]], " by ambition quartile:", [round(v, 2) for v in res["bins_ambition_realised_fraction"]])
json.dump(rep, open(out, "w"), indent=1); print("saved", out)
