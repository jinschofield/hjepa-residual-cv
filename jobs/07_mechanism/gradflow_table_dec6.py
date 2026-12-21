import json, glob, os
H = "/scratch/js16012/hjepa_home/results/diag"; rows = {}
for f in sorted(glob.glob(f"{H}/gradflow_*_g_ts4[234].json")):
    for arm, r in json.load(open(f)).items():
        kind = "resid" if "resid" in arm else "plain"; rows.setdefault((r["env"], kind), []).append(r)
m = lambda xs: sum(xs) / len(xs) if len(xs) else float("nan")
colmean = lambda L: [round(sum(c) / len(c), 2) for c in zip(*L)]
for bed in ("win", "task"):
    print(f"\n== {bed}: mean over training seeds (n seeds) | left at the planner's stop, arrive share, stop step | left at 300 | found plan at stop: step ratio, at box, off data, path/net | grad abs it0")
    for env in ("ant", "fourroom", "pusht", "cube", "scene"):
        for kind in ("plain", "resid"):
            rs = [r for r in rows.get((env, kind), []) if bed in r]
            if not rs: continue
            b = [r[bed] for r in rs]; last = str(max(int(k) for k in b[0]["left_at"]))
            print("%-9s %-5s n=%d | stop %.2f arrive %.2f it %.0f | at%s %.2f arrive %.2f | step %.2f box %.2f off %.2f path/net %.1f | at end: step %.2f box %.2f off %.2f | grad0 %.3f | true_left %.2f" % (
                env, kind, len(rs), m([x["left_stop"] for x in b]), m([x["arrive_stop"] for x in b]), m([x["stop_it"] for x in b]), last, m([x["left_at"][last] for x in b]), m([x["arrive_at"][last] for x in b]),
                m([x["plan_at_min_its"]["step_ratio"] for x in b]), m([x["plan_at_min_its"]["at_box"] for x in b]), m([x["plan_at_min_its"]["off_data"] for x in b]), m([x["plan_at_min_its"]["path_over_net"] for x in b]),
                m([x["plan_at_end"]["step_ratio"] for x in b]), m([x["plan_at_end"]["at_box"] for x in b]), m([x["plan_at_end"]["off_data"] for x in b]), m([x["grad_abs_0"] for x in b]), m([r["true_left_win"] for r in rs])))
            print("            left_at " + " ".join("%s:%.2f" % (k, m([x["left_at"][k] for x in b])) for k in b[0]["left_at"]))
print("\n== persistence of a swapped move (end change / immediate change) and immediate sensitivity, per plan step, mean over seeds")
for env in ("ant", "fourroom", "pusht", "cube", "scene"):
    for kind in ("plain", "resid"):
        rs = rows.get((env, kind), [])
        if rs: print("%-9s %-5s persist %s | sens %s" % (env, kind, colmean([r["persist_k"] for r in rs]), colmean([r["sens_k"] for r in rs])))
