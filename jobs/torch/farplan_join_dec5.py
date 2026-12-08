"""Dec 5: per task, join the offline first plan (diag_farplan.py) with (a) the planner's own logged first plan and (b) task success.
(a) checks that the offline search reproduces the real planner: agreement of 'arrives' (lat_left < 0.3) per task.
(b) asks which property of the first plan goes with success inside one model: state-space arrival, position arrival, physical length.
Success: results/<arm>_fd2/<cfg>/p42/metrics.yaml episode_successes (planner seed 42).  Logs: results/diag/ambition_l2/<arm>_fd2_p42.jsonl."""
import glob, json, os, re, sys
import numpy as np
H = "/scratch/js16012/hjepa_home"; D = H + "/results/diag"
CFG = {"ant": ("ant_l2_seg", ""), "fourroom": ("fourroom_l2_seg", "")}
def successes(arm, cfg):
    f = "%s/results/%s_fd2/%s/p42/metrics.yaml" % (H, arm, cfg)
    if not os.path.exists(f): return None
    txt = open(f).read(); m = re.search(r"episode_successes:\n((?:- (?:true|false)\n)+)", txt)
    return np.array([l.endswith("true") for l in m.group(1).strip().split("\n")]) if m else None
def logged(arm):
    f = "%s/ambition_l2/%s_fd2_p42.jsonl" % (D, arm)
    if not os.path.exists(f): return None
    rows = [json.loads(l) for l in open(f)]
    first = [q for q in rows if q["steps_taken"] == 0 and q["call_idx"] == 0 and q.get("planned_final_to_goal") is not None]
    return np.array([np.sqrt(max(q["planned_final_to_goal"], 0) / q["obs_goal_dist"]) for q in first])
for env in sys.argv[1:] or ["ant", "fourroom"]:
    R = {}
    for f in sorted(glob.glob("%s/farplan_%s_*.json" % (D, env))):
        if not f.endswith("_smoke.json"): R.update(json.load(open(f)))
    print("== %s" % env)
    for a in sorted(R):
        r = R[a]; p = r["plan"]["per_task"]; lat = np.array(p["lat_left"]); xy = np.array(p["xy_left"]); net = np.array(p["xy_net"])
        s = successes(a, CFG[env][0]); lg = logged(a); line = "  %-30s" % a
        if lg is not None and len(lg) == len(lat):
            agree = np.mean((lg < 0.3) == (lat < 0.3)); line += " logged arr %.2f offline arr %.2f agree %.2f rho %.2f |" % (np.mean(lg < 0.3), np.mean(lat < 0.3), agree, np.corrcoef(np.argsort(np.argsort(lg)), np.argsort(np.argsort(lat)))[0, 1])
        else: line += " (no matching log) |"
        if s is not None and len(s) == len(lat):
            def split(x, thr): return "%.2f/%.2f (n%d/%d)" % (s[x < thr].mean() if (x < thr).any() else np.nan, s[x >= thr].mean() if (x >= thr).any() else np.nan, (x < thr).sum(), (x >= thr).sum())
            line += " succ %.2f | succ by lat<0.3 %s | by xy<0.3 %s | by net<median %s" % (s.mean(), split(lat, 0.3), split(xy, 0.3), split(net, np.median(net)))
        else: line += " (no matching success file)"
        print(line)
