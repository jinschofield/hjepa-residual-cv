"""Dec 5: summary of diag_farplan2.py. One row per model and variant (number of starting plans S; box2 = length-2 codes only).
  arrive     share of tasks whose chosen plan ends within 30% of the way (state space)
  init_any   share of tasks where at least one starting plan already ends within 30%
  gain_only  share of tasks that land although no starting plan was within 30%
  init_frac  share of starting plans within 30%
  init_net   position move of a starting plan / start-to-goal distance (median)     init_step  its step / the expert's step
  plan_net, plan_step  the same for the chosen plan;  left = share of the way left (median)"""
import glob, json, sys
D = "/scratch/js16012/hjepa_home/results/diag"
for env in sys.argv[1:] or ["ant", "fourroom"]:
    R = {}
    for f in sorted(glob.glob("%s/farplan2_%s_*.json" % (D, env))):
        if not f.endswith("_smoke.json"): R.update(json.load(open(f)))
    print("== %s (%d models)" % (env, len(R)))
    print("  %-30s %-9s %6s %8s %9s %9s %8s %9s %8s %9s %6s" % ("model", "variant", "arrive", "init_any", "gain_only", "init_frac", "init_net", "init_step", "plan_net", "plan_step", "left"))
    for a in sorted(R):
        vs = sorted([k for k in R[a] if (k.startswith("s") and k[1:].isdigit()) or k.startswith("box2_s")], key=lambda k: (k.startswith("box2"), int(k.split("s")[-1])))
        for v in vs:
            m = R[a][v]["med"]
            print("  %-30s %-9s %6.2f %8.2f %9.2f %9.3f %8.2f %9.2f %8.2f %9.2f %6.2f" % (a, v, m["arrive"], m["init_any"], m["gain_only"], m["init_frac"], m["init_net"], m["init_step"], m["plan_net"], m["plan_step"], m["left"]))
