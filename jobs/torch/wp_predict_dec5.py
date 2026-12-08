"""Dec 5: is waypoint proximity to real paths still a strong predictor of success, across models, per environment?
Waypoint check = diag_waypoint.py, regime 'plan' (the planner's horizon and goal distance), on held-out TRAINING windows.
  w1_off_path   first waypoint's distance to the nearest real state on the true path / real first move   (lower = closer)
  w1_offstates  first waypoint's distance to the nearest real state of other episodes / typical spacing   (lower = closer to the data)
Success = mean over planner seeds of results/<arm>_fd2/<cfg>/p*/metrics.yaml (forced length 2, the standard evaluation).
Printed: Spearman rank correlation across models (negative = closer waypoints go with more success), all models and the main arms only."""
import glob, json, re
import numpy as np
R0 = "/scratch/js16012/hjepa_home/results"
CFG = {"ant": "ant_l2_seg", "fourroom": "fourroom_l2_seg", "pusht": "pusht_l2_seg", "cube": "cube_l2_seg"}
MAIN = re.compile(r"l2o_(fixed2|fixed2_nd|rand_uni_nd|rand_uni|rand_short|rand_long|geo0\.5_nd|fact_fixed2_resid|fact_uni_resid)(_ts4[34])?$")
def succ(arm, cfg):
    v = []
    for m in glob.glob("%s/%s_fd2/%s/p*/metrics.yaml" % (R0, arm, cfg)):
        x = re.search(r"success_rate:\s*([\d.]+)", open(m).read())
        if x: v.append(float(x.group(1)))
    return np.mean(v) if v else None
def rank(x):
    x = np.asarray(x, float); r = np.empty(len(x)); r[x.argsort(kind="mergesort")] = np.arange(len(x)); return r
def rho(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(a) > 2 else float("nan")
for env, cfg in CFG.items():
    W = {}
    for f in sorted(glob.glob("%s/diag/waypoint_%s_s*.json" % (R0, env))): W.update(json.load(open(f)))
    rows = []
    for a, r in W.items():
        if "plan" not in r or "search" not in r["plan"]: continue
        s = succ(a, cfg)
        if s is None: continue
        q = r["plan"]["search"]; g = lambda k: q[k]["median"] if isinstance(q.get(k), dict) else q.get(k)
        rows.append((a, s, g("w1_off_path"), g("w1_offstates"), bool(MAIN.search(a))))
    for label, sel in (("all models", [x for x in rows]), ("main arms", [x for x in rows if x[4]])):
        if len(sel) < 3: print("%-9s %-10s n=%d too few" % (env, label, len(sel))); continue
        s = [x[1] for x in sel]
        print("%-9s %-10s n=%2d  rho(success, off_path) %+.2f   rho(success, offstates) %+.2f   success range %.0f-%.0f" % (
            env, label, len(sel), rho(s, [x[2] for x in sel]), rho(s, [x[3] for x in sel]), min(s), max(s)))
    for a, s, op, os_, mn in sorted([x for x in rows if x[4]], key=lambda t: t[1]):
        print("      %-34s succ %5.1f  off_path %.2f  offstates %.2f" % (a, s, op, os_))
