"""Dec 5: summary of diag_farplan3.py (causal test of the flat goal distance; the planner's real settings incl. its early stop).
Per model and score: arrive = share of first plans ending within 30% of the way in state space; xy_arrive = the same in position;
steps = median search steps before the early stop; plan_net = position move / start-to-goal distance.
Scores: lat (the planner's own), pos (read-out position distance, keeps measuring at range), latpos (both)."""
import glob, json, sys
D = "/scratch/js16012/hjepa_home/results/diag"
for env in sys.argv[1:] or ["ant", "fourroom"]:
    R = {}
    for f in sorted(glob.glob("%s/farplan3_%s_*.json" % (D, env))):
        if not f.endswith("_smoke.json"): R.update(json.load(open(f)))
    print("== %s (%d models)" % (env, len(R)))
    print("  %-30s | %-25s | %-25s | %-25s" % ("model", "lat: arr xyarr steps net", "pos: arr xyarr steps net", "latpos: arr xyarr steps net"))
    for a in sorted(R):
        cells = []
        for v in ("lat", "pos", "latpos"):
            m = R[a].get(v, {}).get("med")
            cells.append("%4.2f %5.2f %5.0f %4.2f" % (m["arrive"], m["xy_arrive"], m["steps"], m["plan_net"]) if m else "pending")
        print("  %-30s | %-25s | %-25s | %-25s" % (a, *cells))
