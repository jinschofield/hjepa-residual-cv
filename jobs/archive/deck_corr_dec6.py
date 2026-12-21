"""Dec 6: numbers for the advisor deck's problem and mechanism slides, all environments with data.
A. Problem 1 vs success: across models, rank correlation of the extra move (anchor_k: disp_k4 / disp_k1) with success.
B. Mechanism 1: first waypoint off the real path (waypoint check, planner regime), plain vs residual, 3 seeds where present.
C. Long range: success per goal distance for plain, residual, length loss, all three (every eval set that exists).
Success = mean over planner seeds of results/<arm>_fd2/<cfg>/p*/metrics.yaml."""
import glob, json, re
import numpy as np
R = "/scratch/js16012/hjepa_home/results"
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_", "scene": "scene_"}
CFG = {"ant": "ant_l2_seg", "fourroom": "fourroom_l2_seg", "pusht": "pusht_l2_seg", "cube": "cube_l2_seg", "scene": "cpu"}
def succ(model, cfg):
    v = []
    for m in glob.glob("%s/%s_fd2/%s/p*/metrics.yaml" % (R, model, cfg)):
        x = re.search(r"success_rate:\s*([\d.]+)", open(m).read())
        if x: v.append(float(x.group(1)))
    return np.mean(v) if v else None
def rank(x): x = np.asarray(x, float); r = np.empty(len(x)); r[x.argsort(kind="mergesort")] = np.arange(len(x)); return r
def rho(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1])
print("== A. extra move vs success across models")
for env in PRE:
    try: d = json.load(open("%s/diag/anchor_k_%s.json" % (R, env)))
    except Exception: print(env, "no anchor file"); continue
    xs, ys, names = [], [], []
    for k, v in d.items():
        m = k.split("/")[-1]; s = succ(m, CFG[env])
        if s is None or not v.get("disp_k1_median"): continue
        xs.append(v["disp_k4_median"] / v["disp_k1_median"]); ys.append(s); names.append(m)
    if len(xs) > 4:
        print("%-9s n=%2d rho(extra move, success) %+.2f  | pts %s" % (env, len(xs), rho(xs, ys), " ".join("%.2f:%.0f" % (a, b) for a, b in sorted(zip(xs, ys)))))
    else: print(env, "too few", len(xs))
print("== B. first waypoint off the real path, plain vs residual")
for env in ["ant", "fourroom", "pusht", "cube", "scene"]:
    W = {}
    for f in glob.glob("%s/diag/waypoint_%s_*.json" % (R, env)):
        try: W.update(json.load(open(f)))
        except Exception: pass
    out = []
    for arm in ["l2o_fixed2", "l2o_fact_fixed2_resid", "l2o_rand_uni", "l2o_fact_uni_resid"]:
        vals = []
        for ts in ["", "_ts43", "_ts44"]:
            r = W.get(PRE[env] + arm + ts)
            if r and "plan" in r: vals.append(r["plan"]["search"]["w1_off_path"]["median"])
        out.append("%s %s" % (arm, " ".join("%.2f" % v for v in vals) or "-"))
    print("%-9s %s" % (env, " | ".join(out)))
print("== C. long range")
for env in PRE:
    cfgs = sorted({c.split("/")[-2] for c in glob.glob("%s/%sl2o_fixed2_fd2/*/p42" % (R, PRE[env]))})
    for c in cfgs:
        row = [succ(PRE[env] + "l2o_" + a, c) for a in ["fixed2", "fact_fixed2_resid", "rand_uni", "fact_uni_resid"]]
        if sum(x is not None for x in row) >= 2: print("%-9s %-26s %s" % (env, c, " ".join("%5.1f" % x if x is not None else "   - " for x in row)))
