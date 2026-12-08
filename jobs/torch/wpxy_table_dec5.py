"""Dec 5: AntMaze plans in POSITION units (diag_wpxy.py output), one row per model.

Planner regime of that check: 9 top-level actions at length 2, goal = the true state 3 segments ahead on held-out
episodes of the training data, 16 restarts, 90 gradient steps, cost on the plan's end only.
  len/direct   xy path length of the chosen plan / straight start-to-goal xy distance   (1 = as long as the straight way)
  end          xy distance of the plan's end from the goal / typical real move per segment
  closest      nearest xy distance of any waypoint to the goal / typical real move
  w1step       xy size of the first imagined step / typical real move
  w1prog       share of the start-to-goal xy distance that the first waypoint removes   (true path: see 'true')
  real4len     xy path length of 4 REAL actions rolled out in imagination / true xy path length
  real4end     end position error of that rollout / typical real move
  s4len        4-action search to the true state 4 ahead: plan xy path length / true xy path length
  s4end        its end position error / typical real move
"""
import json
import sys

H = "/scratch/js16012/hjepa_home/results/diag"
R = {}
for s in range(6):
    try:
        R.update(json.load(open("%s/wpxy_ant_s%d.json" % (H, s))))
    except Exception as e:
        print("missing", s, e)
pat = sys.argv[1:] or ["l2o_fixed2", "l2o_fixed2_ts43", "l2o_fixed2_ts44", "l2o_fixed2_nd", "l2o_rand_uni_nd", "l2o_rand_uni_nd_ts43",
                       "l2o_rand_uni_nd_ts44", "l2o_geo0.5_nd", "l2o_geo0.5_nd_ts43", "l2o_geo0.5_nd_ts44", "l2o_rand_long",
                       "l2o_rand_short", "l2o_rand_short_ts43", "l2o_rand_short_ts44", "l2o_rand_uni", "l2o_rand_uni_ts43",
                       "l2o_rand_uni_ts44", "l2o_fact_fixed2_resid", "l2o_fact_fixed2_resid_ts43", "l2o_fact_fixed2_resid_ts44",
                       "l2o_fact_uni_resid", "l2o_fact_uni_resid_ts43", "l2o_fact_uni_resid_ts44"]
print("%-30s %10s %6s %8s %7s %7s %6s | %8s %8s | %6s %6s" % ("model", "len/direct", "end", "closest", "w1step", "w1prog", "true", "real4len", "real4end", "s4len", "s4end"))
for a in pat:
    r = R.get(a)
    if r is None:
        print("%-30s not in the files" % a)
        continue
    print("%-30s %10.2f %6.2f %8.2f %7.2f %7.2f %6.2f | %8.2f %8.2f | %6.2f %6.2f" % (
        a, r["plan_len_over_direct"], r["plan_end_xy"], r["plan_closest_xy"], r["plan_w1_step_xy"], r["plan_w1_progress_xy"],
        r["true_w1_progress_xy"], r["real4_len_ratio"], r["real4_end_xy"], r["s4_len_ratio"], r["s4_end_xy"]))
print("all models in the files:", " ".join(sorted(R)))
