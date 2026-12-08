"""Dec 5: per-model summary of the real-task planner logs, for the length-loss question.

For every logged model in results/diag/ambition_l2 this prints, on the real evaluation tasks:
  arr1  share of first plans whose imagined end is within 30% of the way to the goal
  left1 median share of the way left at the end of the first plan (distance ratio)
  hist  first plans by share left: <0.1, 0.1-0.3, 0.3-0.7, 0.7-1.0, >1.0
  arrA  the same share over every planning call
  w1    median distance of the first waypoint from the current state, over the distance to the goal
  wleft median share of the way to the waypoint that is left after the agent acts
  prog  median real progress toward the goal per call, as a share of the distance to the goal
  nn    median distance of the chosen top-level actions to the nearest training action (x spacing)
  hz    top-level horizon at the first plan
All distances in the logs are squared, so every ratio here is a square root.
"""
import glob
import json
import os
import sys

import numpy as np

H = "/scratch/js16012/hjepa_home"
D = H + "/results/diag/ambition_l2"
want = sys.argv[1:] or ["", "fourroom_", "pusht_", "cube_"]


def rt(a, b):
    return float(np.sqrt(max(a, 0.0) / b)) if b and b > 0 else float("nan")


def summarise(path):
    rows = [json.loads(l) for l in open(path)]
    first = [q for q in rows if q["steps_taken"] == 0 and q["call_idx"] == 0 and q.get("planned_final_to_goal") is not None]
    f1 = np.array([rt(q["planned_final_to_goal"], q["obs_goal_dist"]) for q in first])
    fa = np.array([rt(q["planned_final_to_goal"], q["obs_goal_dist"]) for q in rows if q.get("planned_final_to_goal") is not None and q["obs_goal_dist"] > 0])
    w1 = np.array([rt(q["subgoal_from_obs"], q["obs_goal_dist"]) for q in first if q.get("subgoal_from_obs") is not None])
    last, wleft, prog = None, [], []
    for q in rows:
        if q["steps_taken"] == 0 and q["call_idx"] == 0:
            last = None
        if last is not None and q.get("realised_prev_subgoal_dist") is not None:
            wleft.append(rt(q["realised_prev_subgoal_dist"], last["subgoal_from_obs"]))
            prog.append((np.sqrt(last["obs_goal_dist"]) - np.sqrt(q["obs_goal_dist"])) / np.sqrt(last["obs_goal_dist"]))
            last = None
        if "l2_actions" in q and q.get("subgoal_to_goal") is not None:
            last = q
    nn = [q["l2_actions"]["nn_dist_over_queue_nn"] for q in rows if "l2_actions" in q]
    hist = np.histogram(f1, bins=[0, 0.1, 0.3, 0.7, 1.0, 99])[0]
    hz = sorted(set(q.get("top_horizon") for q in first))
    return dict(n=len(first), arr1=float(np.mean(f1 < 0.3)), left1=float(np.median(f1)), hist=hist.tolist(),
                arrA=float(np.mean(fa < 0.3)), w1=float(np.median(w1)) if len(w1) else float("nan"),
                wleft=float(np.median(wleft)) if wleft else float("nan"), prog=float(np.median(prog)) if prog else float("nan"),
                nn=float(np.median(nn)) if nn else float("nan"), hz=hz)


for p in want:
    print("== env prefix '%s'" % p)
    files = sorted(glob.glob("%s/%sl2o_*_p42.jsonl" % (D, p)))
    if p == "":
        files = [f for f in files if os.path.basename(f).startswith("l2o_")]
    for f in files:
        name = os.path.basename(f).replace("_p42.jsonl", "")
        try:
            s = summarise(f)
        except Exception as e:
            print("  %-44s FAILED %s" % (name, e))
            continue
        print("  %-44s n=%2d arr1=%.2f left1=%.2f hist=%s arrA=%.2f w1=%.2f wleft=%.2f prog=%+.3f nn=%4.0fx hz=%s" % (
            name, s["n"], s["arr1"], s["left1"], s["hist"], s["arrA"], s["w1"], s["wleft"], s["prog"], s["nn"], s["hz"]))
