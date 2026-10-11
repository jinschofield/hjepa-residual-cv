"""CEM vs GD from the live planning logs (HJEPA_DIAG with per-level action statistics): how far off the training manifold each
solver's chosen macro-actions sit, how saturated its torques are, how bold its waypoints are, and how much of the predicted
progress is realised. Reads results/diag/cem/*_p42.jsonl; writes results/diag/cem_summary.json."""
import glob, json, os, numpy as np
H = os.environ["HJEPA_HOME"]; rep = {}
for f in sorted(glob.glob(f"{H}/results/diag/cem/*_p42.jsonl")):
    arm = os.path.basename(f).replace("_p42.jsonl", ""); rows = [json.loads(l) for l in open(f)]
    def col(path):
        out = []
        for r in rows:
            v = r
            for k in path.split("."):
                v = v.get(k) if isinstance(v, dict) else None
                if v is None: break
            if v is not None: out.append(float(v))
        return np.array(out)
    r = {"calls": len(rows)}
    for lvl in (1, 2):
        for k in ("nn_dist", "nn_dist_over_queue_nn", "z_norm", "dist_to_mean_over_std", "abs_mean", "sat_frac", "step_change"):
            v = col(f"l{lvl}_actions.{k}")
            if len(v): r[f"l{lvl}_{k}"] = float(v.mean())
    amb = col("subgoal_from_obs"); fin = col("planned_final_to_goal"); og = col("obs_goal_dist"); real = col("realised_prev_subgoal_dist")
    r["ambition_subgoal_from_obs"] = float(amb.mean()) if len(amb) else None
    r["realisation_ratio"] = float(real.mean() / amb.mean()) if len(real) and len(amb) else None
    # predicted vs realised: the planner's predicted final goal distance at call t against the measured goal distance at call t+1 (same episode)
    gaps = []
    for a, b in zip(rows[:-1], rows[1:]):
        if b.get("steps_taken", 0) > a.get("steps_taken", 0) and a.get("planned_final_to_goal") is not None:
            gaps.append(b["obs_goal_dist"] - a["planned_final_to_goal"])
    r["optimism_gap_realised_minus_predicted"] = float(np.mean(gaps)) if gaps else None
    prog = [a["obs_goal_dist"] - b["obs_goal_dist"] for a, b in zip(rows[:-1], rows[1:]) if b.get("steps_taken", 0) > a.get("steps_taken", 0)]
    r["mean_progress_per_call"] = float(np.mean(prog)) if prog else None
    rep[arm] = r; print(arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
json.dump(rep, open(f"{H}/results/diag/cem_summary.json", "w"), indent=1); print("saved")
