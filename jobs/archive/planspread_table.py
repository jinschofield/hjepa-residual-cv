"""Merge results/diag/planspread_<env>__<arm>.json into planspread_<env>.json (keyed by arm) and print seed means with ranges.  No torch."""
import glob, json, os, sys
H = "/scratch/js16012/hjepa_home/results/diag"
KEYS = ["best", "median", "worst", "worst_minus_best", "sd", "standout", "pair_moves", "pair_share", "pos_pair_share", "rho_move_left", "move_median", "move_sd", "share_candidates_arrive", "arrive_best_mean"]
def fmt(vs):
    vs = [v for v in vs if v is not None]
    if not vs: return "-"
    m = sum(vs) / len(vs); return "%.3f (%.3f-%.3f, n=%d)" % (m, min(vs), max(vs), len(vs)) if len(vs) > 1 else "%.3f (n=1)" % m
for env in ("ant", "fourroom"):
    R = {}
    for f in sorted(glob.glob(f"{H}/planspread_{env}__*.json")):
        if f.endswith("_quick.json"): continue
        R.update(json.load(open(f)))
    if not R: print(env, "no files"); continue
    json.dump(R, open(f"{H}/planspread_{env}.json", "w"), indent=1)
    print("==", env, "arms:", {a: ("complete" if r.get("complete") else "partial") for a, r in R.items()}, "task distance (moves):", fmt([r["task_dist_moves"] for r in R.values()]))
    rows = [("plain", "free"), ("no length loss", "free"), ("length loss", "free"), ("length loss", "cap")]
    for when in ("start", "stop"):
        print(" --", when)
        for k in KEYS:
            print("   %-24s" % k, " | ".join("%s%s: %s" % (kd, "+cap" if run == "cap" else "", fmt([r[run].get(f"{when}_{k}") for r in R.values() if r["kind"] == kd and run in r])) for kd, run in rows))
    print("   stop_it", " | ".join("%s%s: %s" % (kd, "+cap" if run == "cap" else "", fmt([r[run].get("stop_it") for r in R.values() if r["kind"] == kd and run in r])) for kd, run in rows))
