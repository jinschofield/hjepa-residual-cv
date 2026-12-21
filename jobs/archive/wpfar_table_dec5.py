"""Dec 5: the far-window waypoint check as one table per environment (diag_wpfar.py output).

Held-out TRAINING windows of 4 top-level steps; the search gets 4 actions at length 2 and a terminal cost only.
far = top 10 percent of windows by real start-to-end distance; typical = 40th to 60th percentile.
  left    distance from the imagined end to the goal / start distance (median)          lower is better, 0 = arrives
  >half   share of windows with more than half of the way left
  Wn      waypoints off the true states / the median real move of the set               lower is better
  realWn  the same for the real actions rolled out
"""
import glob
import json
import re
import sys

H = "/scratch/js16012/hjepa_home/results/diag"
envs = sys.argv[1:] or ["ant", "fourroom", "pusht", "cube"]
KEEP = re.compile(r"l2o_(fixed2|fixed2_nd|rand_uni_nd|geo0\.5_nd|rand_long|rand_short|rand_uni|fact_fixed2_resid|fact_uni_resid)(_ts4[34])?$")
ORDER = ["fixed2", "fixed2_nd", "rand_long", "rand_uni_nd", "geo0.5_nd", "rand_short", "rand_uni", "fact_fixed2_resid", "fact_uni_resid"]
for env in envs:
    R = {}
    for f in sorted(glob.glob("%s/wpfar_%s_s*.json" % (H, env))):
        R.update(json.load(open(f)))
    print("== %s (%d models in the files)" % (env, len(R)))
    print("  %-36s | far: left  >half    Wn  realWn | typical: left  >half    Wn  realWn" % "model")
    rows = []
    for a, r in R.items():
        m = KEEP.search(a)
        if not m:
            continue
        rows.append((ORDER.index(m.group(1)), a, r))
    for _, a, r in sorted(rows, key=lambda t: (t[0], t[1])):
        f_, t_ = r["far"], r["typical"]
        print("  %-36s | %9.2f %6.2f %5.2f %7.2f | %13.2f %6.2f %5.2f %7.2f" % (
            a, f_["left_median"], f_["left_share_over_half"], f_["Wn"], f_["real_Wn"],
            t_["left_median"], t_["left_share_over_half"], t_["Wn"], t_["real_Wn"]))
