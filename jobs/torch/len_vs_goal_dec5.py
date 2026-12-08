"""Dec 5: does the plan arrive, and does the task succeed, as a function of how far the goal is in time?

Per logged model (results/diag/ambition_l2): for each of the 50 tasks,
  T      length of the expert trip that defines the task, in env steps (chunks: loaded_eval_original_lengths)
  left   share of the way left at the imagined end of the first top-level plan (distance ratio)
  suc    task solved
The plan itself always spans  horizon x 2 level-1 steps x 5 env steps  (the length input is held at 2).
Printed: tasks split at T into thirds (short / middle / long trips): share of first plans that arrive (left < 0.3) and success;
rank correlations; and success of the tasks whose first plan arrives against the others.
"""
import glob
import json
import os
import sys

import numpy as np

H = "/scratch/js16012/hjepa_home"
D = H + "/results/diag/ambition_l2"
want = sys.argv[1:] or ["", "fourroom_", "pusht_", "cube_"]


def rank(x):
    x = np.asarray(x, float)
    order = x.argsort(kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    a, b = rank(a), rank(b)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


for p in want:
    files = sorted(glob.glob("%s/%sl2o_*_p42.jsonl" % (D, p)))
    if p == "":
        files = [f for f in files if os.path.basename(f).startswith("l2o_")]
    print("== env prefix '%s'" % p)
    for f in files:
        name = os.path.basename(f).replace("_p42.jsonl", "")
        rows = [json.loads(l) for l in open(f)]
        first = [q for q in rows if q["steps_taken"] == 0 and q["call_idx"] == 0 and q.get("planned_final_to_goal") is not None]
        left = np.array([np.sqrt(max(q["planned_final_to_goal"], 0) / q["obs_goal_dist"]) for q in first])
        hz = first[0].get("top_horizon") if first else None
        ch = sorted(glob.glob(f.replace(".jsonl", "_eval/chunks/tasks_*.json")))
        T, suc = [], []
        for c in ch:
            d = json.load(open(c))
            T += list(d.get("loaded_eval_original_lengths") or [])
            suc += [bool(x) for x in d.get("episode_successes") or []]
        if len(T) != len(left) or len(suc) != len(left) or not len(left):
            print("  %-40s tasks do not line up: plans %d, lengths %d, outcomes %d" % (name, len(left), len(T), len(suc)))
            continue
        T, suc = np.array(T, float), np.array(suc, float)
        arr = (left < 0.3).astype(float)
        q1, q2 = np.quantile(T, [1 / 3, 2 / 3])
        parts = [T <= q1, (T > q1) & (T <= q2), T > q2]
        seg = " ".join("%.0f-%.0f:arr %.2f suc %.2f (n%d)" % (T[m].min(), T[m].max(), arr[m].mean(), suc[m].mean(), m.sum()) for m in parts if m.sum())
        sa = suc[arr == 1].mean() if arr.sum() else float("nan")
        sn = suc[arr == 0].mean() if (1 - arr).sum() else float("nan")
        print("  %-40s plan=%3d steps | T med %.0f | %s | rho(T,left) %+.2f rho(T,suc) %+.2f | suc if plan arrives %.2f (n%d) else %.2f (n%d)" % (
            name, hz * 10, np.median(T), seg, spearman(T, left), spearman(T, suc), sa, arr.sum(), sn, (1 - arr).sum()))
