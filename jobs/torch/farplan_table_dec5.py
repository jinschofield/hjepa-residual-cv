"""Dec 5: summary of diag_farplan.py (first top-level plan on the real evaluation tasks, offline, in position units).
One block per environment.  Columns (medians over the 50 tasks unless named 'arr'):
  arr      share of plans whose imagined end is within 30% of the way, in the model's state space (as the planner logs)
  xyarr    the same in position units
  lat      share of the way left in state space          xy   share of the way left in position
  net      position move of the plan / start-to-goal distance (<1 = physically short)
  along    part of that move along the start-to-goal direction
  rest     share left of the state-space distance the position read-out does not explain
  step     imagined position step / the expert's step over the same time
Variants: plan (as the planner) | real (the expert's own codes, no search) | oracle (search started from the expert's codes)
          long (+5 actions) | strong (3x steps) | fd3 / fd1 (length input 3 / 1) | box2 (length-2 code box)"""
import glob, json, sys
D = "/scratch/js16012/hjepa_home/results/diag"
for env in sys.argv[1:] or ["ant", "fourroom"]:
    R = {}
    for f in sorted(glob.glob("%s/farplan_%s_*.json" % (D, env))):
        if f.endswith("_smoke.json"): continue
        R.update(json.load(open(f)))
    print("== %s (%d models)" % (env, len(R)))
    print("  %-30s %5s %5s | plan: %5s %5s %5s %5s %5s %5s %5s %5s | real: %5s %5s %5s %5s | arr: %6s %5s %6s %5s %5s %5s" % (
        "model", "r2", "perr", "arr", "xyarr", "lat", "xy", "net", "along", "rest", "step", "arr", "lat", "xy", "net", "oracle", "long", "strong", "fd3", "fd1", "box2"))
    for a in sorted(R):
        r = R[a]; p = r["plan"]["med"]; q = r["real"]["med"]; g = lambda k: r[k]["med"]["arrive"] if k in r else float("nan")
        print("  %-30s %5.2f %5.2f | %11.2f %5.2f %5.2f %5.2f %5.2f %5.2f %5.2f %5.2f | %11.2f %5.2f %5.2f %5.2f | %11.2f %5.2f %6.2f %5.2f %5.2f %5.2f" % (
            a, r["probe_r2_val"], r["probe_err_eval_over_step"], p["arrive"], p["xy_arrive"], p["lat_left"], p["xy_left"], p["xy_net"], p["xy_along"], p["rest_left"], p["step_xy"],
            q["arrive"], q["lat_left"], q["xy_left"], q["xy_net"], g("oracle"), g("long"), g("strong"), g("fd3"), g("fd1"), g("box2")))
    if R:
        a0 = sorted(R)[0]; print("  geometry along the expert trip (%s): %s" % (a0, {k: round(v, 2) for k, v in R[a0]["geometry"].items()}))
        print("  expert path / straight line %.2f, start-goal xy %.2f, expert step %.2f" % (R[a0]["expert_path_over_direct"], R[a0]["start_goal_xy"], R[a0]["expert_step_xy"]))
