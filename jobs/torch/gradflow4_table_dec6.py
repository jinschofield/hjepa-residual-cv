import json, glob
H = "/scratch/js16012/hjepa_home/results/diag"; r2 = lambda L: [round(x, 1) for x in L]
for tag, name in (("h", "no penalty"), ("m", "imagined states kept near real states")):
    print("==", name)
    for f in sorted(glob.glob(f"{H}/gradflow2_*_{tag}_ts4[234].json")):
        for arm, r in json.load(open(f)).items():
            for bed in ("win", "task"):
                t = r.get(bed)
                if not t: continue
                last = str(max(int(k) for k in t["left_at"]))
                print("%-38s %-4s stop %.2f (arrive %.2f, it %3.0f) | at %s: %.2f (arrive %.2f) | ref %.1f | offman at stop %s | at end %s" % (arm, bed, t["left_stop"], t["arrive_stop"], t["stop_it"], last, t["left_at"][last], t["arrive_at"][last], r.get("man_ref", max(r["offman_true_k"])), r2(t["plan_at_min_its"]["offman_k"][::3]), r2(t["plan_at_end"]["offman_k"][::3])))
