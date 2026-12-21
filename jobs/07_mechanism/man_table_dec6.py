import glob, json, os, re
R = "/scratch/js16012/hjepa_home/results"
def load(arm, tags):
    for t in tags:
        d = f"{R}/{arm}_fd2/{t}/p42"; m = f"{d}/metrics.yaml"; out = {}
        for f in glob.glob(f"{d}/chunks/tasks_*.json"):
            a = int(re.search(r"tasks_(\d+)-", f).group(1)); j = json.load(open(f))
            for i, (s, L) in enumerate(zip(j["episode_successes"], j["loaded_eval_original_lengths"])): out[a + i] = (bool(s), L)
        if out: return out, os.path.exists(m)
    return {}, False
arms = {"plain": ["fourroom_l2o_fixed2", "fourroom_l2o_fixed2_ts43", "fourroom_l2o_fixed2_ts44"], "resid": ["fourroom_l2o_fact_fixed2_resid", "fourroom_l2o_fact_fixed2_resid_ts43", "fourroom_l2o_fact_fixed2_resid_ts44"]}
conds = [("w=0", ["wp", "fourroom_l2_seg"]), ("w=0.3", ["man03"]), ("w=1", ["man1"])]
ref, _ = load("fourroom_l2o_fixed2", ["wp", "fourroom_l2_seg"]); Ls = sorted(v[1] for v in ref.values()); c1, c2 = Ls[len(Ls) // 3], Ls[2 * len(Ls) // 3]
print("task length thirds: short <= %d < mid <= %d < long (n=%d tasks)" % (c1, c2, len(Ls))); pct = lambda xs: "%3.0f" % (100 * sum(xs) / len(xs)) if xs else "  -"
tab = {}
for kind, al in arms.items():
    for cn, tags in conds:
        for a in al:
            d, fin = load(a, tags); s = [v[0] for v in d.values()]
            sh = [v[0] for v in d.values() if v[1] <= c1]; mi = [v[0] for v in d.values() if c1 < v[1] <= c2]; lo = [v[0] for v in d.values() if v[1] > c2]
            tab[(kind, cn, a)] = (d, fin)
            print("%-5s %-5s %-38s n=%2d%s all %s | short %s mid %s long %s" % (kind, cn, a, len(s), " " if fin else "*", pct(s), pct(sh), pct(mi), pct(lo)))
print("\ngap residual minus plain, per seed pair, tasks both arms have finished (* = not final)")
for cn, _ in conds:
    row = []
    for ap, ar in zip(arms["plain"], arms["resid"]):
        dp, fp = tab[("plain", cn, ap)]; dr, fr = tab[("resid", cn, ar)]; ks = sorted(set(dp) & set(dr))
        if not ks: row.append("   -"); continue
        for nm, sel in (("all", lambda L: True), ("long", lambda L: L > c2), ("short", lambda L: L <= c1)):
            kk = [k for k in ks if sel(dp[k][1])]
            if kk: row.append("%s %+4.0f (n=%d)" % (nm, 100 * (sum(dr[k][0] for k in kk) - sum(dp[k][0] for k in kk)) / len(kk), len(kk)))
        row.append("|")
    print(cn, " ".join(row))
