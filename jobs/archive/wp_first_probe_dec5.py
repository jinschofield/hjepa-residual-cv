"""Dec 5: per-model and within-model reading of the instrumented first-plan file (wp_first.json).

Per model: success, and the medians of
  w1_move  imagined distance of the first waypoint from the start, over start-to-goal distance
  w1_left  imagined distance of the first waypoint from the goal, over start-to-goal distance
  end_move imagined distance of the plan's end from the start, over start-to-goal distance
  end_left imagined distance of the plan's end from the goal, over start-to-goal distance
Within model: success of the tasks below and above the model's median of each measure.
"""
import json
import statistics as st
import sys

W = json.load(open("/scratch/js16012/hjepa_home/results/diag/wp_first.json"))
envs = sys.argv[1:] or ["fourroom", "pusht", "cube"]
for env in envs:
    print("== " + env)
    for k in sorted(W):
        if not k.startswith("wp/%s_" % env):
            continue
        v = [t for t in W[k] if t.get("first")]
        suc = 100.0 * sum(1 for t in v if t["success"]) / len(v)
        line = "  %-34s n=%2d suc=%5.1f" % (k[3:], len(v), suc)
        for m in ("w1_move", "w1_left", "end_move", "end_left"):
            x = [t["first"][m] for t in v]
            med = st.median(x)
            lo = [t for t in v if t["first"][m] <= med]
            hi = [t for t in v if t["first"][m] > med]
            sl = 100.0 * sum(1 for t in lo if t["success"]) / max(len(lo), 1)
            sh = 100.0 * sum(1 for t in hi if t["success"]) / max(len(hi), 1)
            line += " | %s %.2f (suc low %.0f / high %.0f)" % (m, med, sl, sh)
        line += " | calls %.0f" % st.median([t["calls"] for t in v])
        print(line)
