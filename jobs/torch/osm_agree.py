import json, glob, re, sys, os
R = "/scratch/js16012/hjepa_home/results"
def load(d):
    out = {}
    for f in glob.glob(f"{d}/chunks/tasks_*.json"):
        a = int(re.search(r"tasks_(\d+)-", f).group(1)); j = json.load(open(f))
        for i, s in enumerate(j["episode_successes"]): out[a + i] = bool(s)
    return out
for arm, ref, test, K in [(a, r, t, int(k)) for a, r, t, k in (x.split(":") for x in sys.argv[1:])]:
    g = load(f"{R}/{arm}/{ref}/p42"); c = load(f"{R}/{arm}/{test}/p42")
    ks = sorted(set(g) & set(c)); first = [k for k in ks if k < K]; later = [k for k in ks if k >= K]
    ag = lambda kk: "%d/%d" % (sum(g[k] == c[k] for k in kk), len(kk))
    print(f"{arm:42s} {ref}->{test} K={K}: agree first {ag(first)} later {ag(later)} | succ ref {sum(g[k] for k in ks)} test {sum(c[k] for k in ks)} | later succ ref {sum(g[k] for k in later)} test {sum(c[k] for k in later)}")
