"""Summarise the per-call top-level planning logs written by HierarchicalSolver (HJEPA_DIAG): per arm, mean latent distance of the
proposed first waypoint from the current state ('ambition'), its distance to the goal, how close the agent actually got to the
previous waypoint ('realisation'), and the per-call drop in latent goal distance (progress), overall and per success/failure."""
import glob, json, os, sys, numpy as np
H = os.environ["HJEPA_HOME"]; rep = {}
for f in sorted(glob.glob(f"{H}/results/diag/ambition/*_p42.jsonl")):
    arm = os.path.basename(f).replace("_p42.jsonl", ""); rows = [json.loads(l) for l in open(f)]
    # episodes: steps_taken resets to 0 at each new task
    eps, cur = [], []
    for r in rows:
        if r["steps_taken"] == 0 and cur: eps.append(cur); cur = []
        cur.append(r)
    if cur: eps.append(cur)
    met = json.load(open(f"{H}/results/diag/ambition/{arm}_p42_eval/metrics.yaml".replace("metrics.yaml", "metrics.yaml"))) if False else None
    amb = [r["subgoal_from_obs"] for r in rows if "subgoal_from_obs" in r]; s2g = [r["subgoal_to_goal"] for r in rows if "subgoal_to_goal" in r]
    real = [r["realised_prev_subgoal_dist"] for r in rows if r.get("realised_prev_subgoal_dist") is not None]
    prog = []
    for e in eps:
        d = [r["obs_goal_dist"] for r in e]; prog.extend(np.diff(d) * -1)
    first_last = [(e[0]["obs_goal_dist"], e[-1]["obs_goal_dist"]) for e in eps]
    rep[arm] = dict(calls=len(rows), episodes=len(eps), ambition_subgoal_from_obs=float(np.mean(amb)), subgoal_to_goal=float(np.mean(s2g)),
                    realised_dist_to_prev_subgoal=float(np.mean(real)) if real else None, realisation_ratio=float(np.mean(real) / np.mean(amb)) if real else None,
                    mean_progress_per_call=float(np.mean(prog)), frac_calls_with_progress=float(np.mean(np.array(prog) > 0)),
                    mean_obs_goal_first=float(np.mean([a for a, _ in first_last])), mean_obs_goal_last=float(np.mean([b for _, b in first_last])))
    print(arm, json.dumps(rep[arm]), flush=True)
json.dump(rep, open(f"{H}/results/diag/ambition_summary.json", "w"), indent=1); print("saved")
