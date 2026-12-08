"""Dec 5: the Cube waypoint check (diag_waypoint.py, waypoint_cube_s*.json) for the length arms, next to Cube success.
Regime 'plan': 2 top-level actions, goal = real state 2 segments ahead (the planner's own regime), length input 2.
  w1_off_path   distance from the first waypoint to the nearest real state on the true path / real first move   (lower = more realistic)
  w1_offstates  distance from the first waypoint to the nearest real state of other episodes / typical spacing
  w1_off_true   first waypoint off the true state one segment ahead / real first move
  w1_size       first waypoint's distance from the start / real first move  (1 = as big as the real first move)
  w1_progress   share of the start-to-goal distance removed by the first waypoint
  cost          final imagined distance to the goal / start distance
Success: cube_l2_seg, mean of 3 planner seeds, forced length 2 (results/<arm>_fd2)."""
import glob, json, re, os
D = "/scratch/js16012/hjepa_home/results"
R = {}
for f in sorted(glob.glob(D + "/diag/waypoint_cube_s*.json")):
    R.update(json.load(open(f)))
def succ(a):
    v = []
    for m in glob.glob("%s/%s_fd2/cube_l2_seg/p*/metrics.yaml" % (D, a)):
        x = re.search(r"success_rate:\s*([\d.]+)", open(m).read())
        if x: v.append(float(x.group(1)))
    return sum(v) / len(v) if v else float("nan")
pat = re.compile(r"cube_l2o_(fixed2|fixed2_nd|rand_long|rand_uni_nd|geo0\.5_nd|rand_short|rand_uni|fact_fixed2_resid|fact_uni_resid)(_ts4[34])?$")
order = ["fixed2", "fixed2_nd", "rand_long", "rand_uni_nd", "geo0.5_nd", "rand_short", "rand_uni", "fact_fixed2_resid", "fact_uni_resid"]
rows = []
for a, r in R.items():
    m = pat.search(a)
    if m and "plan" in r: rows.append((order.index(m.group(1)), a, r))
print("%-32s %6s | %8s %8s %8s %7s %7s %6s | real: %8s %7s" % ("model", "succ", "off_path", "offstat", "off_true", "size", "prog", "cost", "off_path", "size"))
for _, a, r in sorted(rows):
    s, q = {k: v["median"] for k, v in r["plan"]["search"].items()}, {k: v["median"] for k, v in r["plan"]["real"].items()}
    print("%-32s %6.1f | %8.2f %8.2f %8.2f %7.2f %7.2f %6.2f | %14.2f %7.2f" % (a, succ(a), s["w1_off_path"], s["w1_offstates"], s.get("w1_off_true", float("nan")), s["w1_size"], s["w1_progress"], s["cost"], q["w1_off_path"], q["w1_size"]))
