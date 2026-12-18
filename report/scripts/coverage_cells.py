#!/usr/bin/env python3
"""QRL heads trained on reduced data (AntMaze, training seed 42): cell means and paired task bootstrap.
Reads chunk json files only. Same statistic as /scratch/js16012/tmp/bypass/bm16/paired.py (10,000 resamples, seed 0).
Usage: python3 report/scripts/coverage_cells.py > report/data/coverage_cells.txt"""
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
    if a is None or b is None: return "not finished"
    d = [100 * (x - y) for x, y in zip(a[1], b[1])]; r = random.Random(seed); m = len(d)
    bs = sorted(sum(d[r.randrange(m)] for _ in range(m)) / m for _ in range(n)); lo, hi = bs[int(0.025 * n)], bs[int(0.975 * n) - 1]
    return f"{sum(d) / m:+.1f} [{lo:+.1f}, {hi:+.1f}]" + (" *" if lo > 0 or hi < 0 else "")
P, R = "l2o_fixed2_fd2", "l2o_fact_fixed2_resid_fd2"
for cfg, name in (("ant_l2_seg", "standard goals"), ("ant_l2_seg_d5", "five cells")):
    for f, root in (("_f10", T), ("_f25", T), ("", B)):
        pl = load(f"{root}{P}/{cfg}_dc_qrl{f}")
        rs = load(f"{T}{R}/{cfg}_dc_qrl{f or '_f100'}")
        print(f"{name}, share {f[2:] or '100'}%: plain + QRL {fmt(pl)} | residual + QRL {fmt(rs)} | residual - plain {paired(rs, pl)}")
