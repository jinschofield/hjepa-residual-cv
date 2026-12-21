import json, glob
H = "/scratch/js16012/hjepa_home/results/diag"; r2 = lambda L: [round(x, 2) for x in L]
for f in sorted(glob.glob(f"{H}/gradflow2_*_h_ts4[234].json")):
    for arm, r in json.load(open(f)).items():
        t = r.get("task")
        if not t: continue
        print(arm, "| real states %.2f, true-plan rollouts %s" % (r["offman_real"], r2(r["offman_true_k"])))
        for w in ("plan_at_min_its", "plan_at_end"):
            p = t[w]; print("   %-16s left %.2f xy_left %.2f | offman_k %s | step_k %s | xyprog_k %s" % (w, p["left"], p["xy_left"], r2(p["offman_k"]), r2(p["step_k"]), r2(p["xyprog_k"])))
