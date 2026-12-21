"""Dec 6 late: AntMaze erase runs (GPU, three planner seeds per model) against the normal run (tag ant_l2_seg) on the same task indices."""
import glob, json, os, re
R = "/scratch/js16012/hjepa_home/results"
def run(arm, tag, p):
    d = f"{R}/{arm}_fd2/{tag}/{p}"; out = {}
    for f in glob.glob(f"{d}/chunks/tasks_*.json"):
        a = int(re.search(r"tasks_(\d+)-", f).group(1))
        try: j = json.load(open(f))
        except Exception: continue
        for i, s in enumerate(j["episode_successes"]): out[a + i] = bool(s)
    return out, os.path.exists(f"{d}/metrics.yaml")
for kind, base in (("resid", "l2o_fact_fixed2_resid"), ("plain", "l2o_fixed2")):
    for s in ("", "_ts43", "_ts44"):
        for p in ("p42", "p43", "p44"):
            t, fin = run(base + s, "erase", p); n, _ = run(base + s, "ant_l2_seg", p); ks = sorted(set(t) & set(n))
            if ks: print("%-5s %-28s %s n=%2d%s  erase %3.0f   normal %3.0f" % (kind, base + s, p, len(ks), " " if fin else "*", 100 * sum(t[k] for k in ks) / len(ks), 100 * sum(n[k] for k in ks) / len(ks)))
            else: print("%-5s %-28s %s no erase tasks finished" % (kind, base + s, p))
