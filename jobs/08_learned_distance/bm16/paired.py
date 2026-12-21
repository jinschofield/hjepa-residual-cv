#!/usr/bin/env python3
"""Dec 17: per-task success tables and paired task bootstrap (reads chunk json files only; safe on the login node).
load(dir) -> (per-seed success %, per-task mean over planner seeds) for a results cell with p42/p43/p44; None if not complete."""
import glob, json, os, random
T = "/scratch/js16012/hjepa_home/results/"; B = "/scratch/js16012/burst_results/"
def load(d, seeds=(42, 43, 44), n=50):
    per = []
    for s in seeds:
        v = {}
        for c in glob.glob(f"{d}/p{s}/chunks/tasks_*.json"):
            a, b = os.path.basename(c)[6:-5].split("-"); ok = json.load(open(c))["episode_successes"]
            for i, x in zip(range(int(a), int(b)), ok): v[i] = float(bool(x))
        if len(v) < n or not os.path.exists(f"{d}/p{s}/metrics.yaml"): return None
        per.append([v[i] for i in range(n)])
    return [100 * sum(p) / n for p in per], [sum(p[i] for p in per) / len(per) for i in range(n)]
def fmt(c): return "not finished" if c is None else f"{sum(c[0]) / len(c[0]):.1f} ({'/'.join(f'{x:.0f}' for x in c[0])})"
def paired(a, b, n=10000, seed=0):
    """mean(a) - mean(b) in points, 95% percentile interval, paired bootstrap over tasks"""
    if a is None or b is None: return "not finished"
    d = [100 * (x - y) for x, y in zip(a[1], b[1])]; r = random.Random(seed); m = len(d)
    bs = sorted(sum(d[r.randrange(m)] for _ in range(m)) / m for _ in range(n)); lo, hi = bs[int(0.025 * n)], bs[int(0.975 * n) - 1]
    return f"{sum(d) / m:+.1f} [{lo:+.1f}, {hi:+.1f}]" + (" *" if lo > 0 or hi < 0 else "")
