"""Dec 9: table and decision for the transplant test (rule in transplant_prediction_dec9.md). Reads transplant_dec9_ant.json and transplant_dec9_rest.json."""
import json, numpy as np
B = "/scratch/js16012/tmp/bypass/"; R = {}
for t in ("_ant", "_rest"):
    try: R.update(json.load(open(B + "transplant_dec9%s.json" % t)))
    except FileNotFoundError: print("missing", t)
print("%-46s %6s %6s %6s %6s %6s | %6s %6s %6s" % ("env/arm", "Dfar", "Dnear", "dself", "dstay", "dmove", "R2abs", "R2dsp", "R2st"))
agg = {}
for k, v in R.items():
    print("%-46s %6.2f %6.2f %6.2f %6.2f %6.2f | %6.2f %6.2f %6.2f" % (k, v["far"]["D"], v["near"]["D"], v["all"]["d_self"], v["far"]["d_stay"], v["far"]["d_move"], v["probe_r2"]["abs"], v["probe_r2"]["disp"], v["probe_r2"]["start"]))
    agg.setdefault(v["env"], {}).setdefault("resid" if v["resid"] else "plain", []).append(v["far"]["D"])
passes = fails = 0
for env in ("fourroom", "ant", "pusht", "cube", "scene"):
    if env not in agg or len(agg[env]) < 2: continue
    p, r = np.mean(agg[env]["plain"]), np.mean(agg[env]["resid"]); ok = p > 0.5 and p >= r + 0.2; bad = p <= r
    if env != "scene": passes += ok; fails += bad
    print("%-9s plain D_far %.3f (n=%d)  resid %.3f (n=%d)  pass-criterion %s  fail-criterion %s%s" % (env, p, len(agg[env]["plain"]), r, len(agg[env]["resid"]), ok, bad, "  (not counted)" if env == "scene" else ""))
print("H:", "PASSES" if passes >= 3 else ("FAILS" if fails >= 2 else "INCONCLUSIVE"), "(pass in %d of 4, plain <= resid in %d of 4)" % (passes, fails))
