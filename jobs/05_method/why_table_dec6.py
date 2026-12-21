import json, glob, sys
H = "/scratch/js16012/hjepa_home/results/diag"; tag = sys.argv[1] if len(sys.argv) > 1 else "w2"; m = lambda xs: sum(xs) / len(xs); rng = lambda xs: "%.2f (%.2f-%.2f)" % (m(xs), min(xs), max(xs))
for env in ("ant", "fourroom", "pusht", "cube", "scene"):
    try: d = json.load(open(f"{H}/why_{env}_{tag}.json"))
    except Exception: print(env, "no file"); continue
    for kind in ("plain", "resid"):
        rs = [r for a, r in d.items() if ("resid" in a) == (kind == "resid")]
        if not rs: continue
        print("%-8s %-5s n=%d | A at 1x/4x: move %s / %s | gain_far %s / %s | cos_far %.2f / %.2f | gain_near %.2f / %.2f | cos_near %.2f / %.2f | copy_err %.2f / %.2f" % (env, kind, len(rs),
              rng([r["A"]["1"]["move"] for r in rs]), rng([r["A"]["4"]["move"] for r in rs]), rng([r["A"]["1"]["gain_far"] for r in rs]), rng([r["A"]["4"]["gain_far"] for r in rs]),
              m([r["A"]["1"]["cos_far"] for r in rs]), m([r["A"]["4"]["cos_far"] for r in rs]), m([r["A"]["1"]["gain_near"] for r in rs]), m([r["A"]["4"]["gain_near"] for r in rs]),
              m([r["A"]["1"]["cos_near"] for r in rs]), m([r["A"]["4"]["cos_near"] for r in rs]), m([r["A"]["1"]["copy_err_far"] for r in rs]), m([r["A"]["4"]["copy_err_far"] for r in rs])))
        for t in ("0.1", "0.25", "0.5"):
            print("            B t=%s push %.2f steps | toward a far state: keep 1 step %s, 8 steps %s | random direction: 1 step %s, 8 steps %s" % (t, m([r["B"][t]["push"] for r in rs]),
                  rng([r["B"][t]["keep1"] for r in rs]), rng([r["B"][t]["keepK"] for r in rs]), rng([r["B"][t]["keep1r"] for r in rs]), rng([r["B"][t]["keepKr"] for r in rs])))
