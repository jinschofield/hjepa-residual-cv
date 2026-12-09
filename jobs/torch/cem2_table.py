"""Dec 8: CEM at level 2 against gradient descent, plain against the residual (prediction: cem_resid_prediction_dec8.md).
Prints tasks solved (%) per training seed, the gain (residual minus plain, mean over seeds) and r = CEM gain / GD gain per environment.
Unfinished runs are scored on their finished tasks and marked with the count. Usage: python3 cem2_table.py"""
import glob, json, os, re
H = "/scratch/js16012/hjepa_home/results"
def score(d):
    m = os.path.join(d, "p42", "metrics.yaml")
    if os.path.exists(m):
        for line in open(m):
            if line.startswith("success_rate:"): return float(line.split()[1]), 50
    ch = sorted(glob.glob(os.path.join(d, "p42", "chunks", "tasks_*.json")))
    if not ch: return None, 0
    s = sum(bool(json.load(open(c)).get("episode_successes", [False])[0]) for c in ch)
    return 100.0 * s / len(ch), len(ch)
def gd_ref(env, arm, seed):
    d = f"{H}/{env}_{arm}{seed}_fd2"
    v, n = score(f"{d}/wp")
    return (v, n) if v is not None else score(f"{d}/{env}_l2_seg")
rows = {}
for env in ("fourroom", "pusht", "cube"):
    out = {}
    for arm in ("l2o_fixed2", "l2o_fact_fixed2_resid"):
        for seed in ("", "_ts43", "_ts44"):
            out[(arm, seed, "GD")] = gd_ref(env, arm, seed)
            out[(arm, seed, "CEM")] = score(f"{H}/{env}_{arm}{seed}_fd2/cem2")
    print(f"\n{env}")
    gains = {}
    for pl in ("GD", "CEM"):
        cells, g = [], []
        for seed in ("", "_ts43", "_ts44"):
            p, pn = out[("l2o_fixed2", seed, pl)]; r, rn = out[("l2o_fact_fixed2_resid", seed, pl)]
            fmt = lambda v, n: "  -  " if v is None else (f"{v:5.1f}" + ("" if n == 50 else f"({n})"))
            cells.append(f"plain {fmt(p, pn)} resid {fmt(r, rn)}")
            if p is not None and r is not None: g.append(r - p)
        gains[pl] = sum(g) / len(g) if g else None
        print(f"  {pl:3s} " + " | ".join(cells) + (f"  gain {gains[pl]:+.1f} over {len(g)} seeds" if g else ""))
    if gains["GD"] and gains["CEM"] is not None: print(f"  r = CEM gain / GD gain = {gains['CEM'] / gains['GD']:.2f}")
