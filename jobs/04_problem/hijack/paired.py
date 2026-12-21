"""Paired residual - plain per task, bootstrap 95% CI over tasks (10k), sign counts; all / both fail / both solve. No torch.
Usage: paired.py <dir> <tag>"""
import json, sys, numpy as np
D, TAG = sys.argv[1], sys.argv[2]
H = json.load(open(f"{D}/hijack_summary{TAG}.json"))["per_task"]; F = json.load(open(f"{D}/forget_summary{TAG}.json"))["per_task"]
def get(m):
    out = {}
    for t, f in F[m].items():
        h = H[m].get(str(t)) or H[m].get(t)
        if h is None: continue
        out[int(t)] = dict(succ=f["succ"], track=f["track_med"], flip=f["flip"], eff=f["eff"], nn=h["nn"],
                           pa=h["prom"] / h["ach"] if h["ach"] > 0.5 else np.nan, short=(h["prom"] - h["ach"]) / max(h["n"], 1))
    return out
P, R = get("plain"), get("residual"); T = sorted(set(P) & set(R))
M = [("track", "1. plan tracks reality (median ratio)", "{:+.3f}"), ("flip", "2. replans flipping direction (share)", "{:+.3f}"),
     ("pa", "3a. promised/achieved (task sum ratio; tasks with >0.5 m total real progress)", "{:+.2f}"), ("short", "3b. promised - achieved per plan (m)", "{:+.3f}"),
     ("nn", "4. median nn ratio of planned z", "{:+.2f}"), ("eff", "5. path efficiency", "{:+.3f}")]
better_if_lower = {"flip", "pa", "short", "nn"}
rng = np.random.default_rng(0)
L = [f"Paired residual - plain, by task (seed-42 twins, one CPU process per task). Tasks in both runs: {len(T)}. Plain solved {sum(P[t]['succ'] for t in T)}, residual solved {sum(R[t]['succ'] for t in T)}.", ""]
for sub, sel in (("all tasks", T), ("both fail", [t for t in T if not P[t]["succ"] and not R[t]["succ"]]), ("both solve", [t for t in T if P[t]["succ"] and R[t]["succ"]])):
    L += [f"### {sub} (n = {len(sel)})", "| measure | plain mean | residual mean | diff (res - plain) | 95% CI | residual better / worse / tie |", "|---|---|---|---|---|---|"]
    for k, name, fmt in M:
        d = np.array([R[t][k] - P[t][k] for t in sel], dtype=float); ok = np.isfinite(d); d = d[ok]
        if len(d) < 2: L.append(f"| {name} | - | - | - | - | n={len(d)} |"); continue
        pm = np.nanmean([P[t][k] for t, o in zip(sel, ok) if o]); rm = np.nanmean([R[t][k] for t, o in zip(sel, ok) if o])
        bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        sgn = -1 if k in better_if_lower else 1; b = int((sgn * d > 1e-9).sum()); w = int((sgn * d < -1e-9).sum())
        L.append(f"| {name} | {pm:.3f} | {rm:.3f} | {fmt.format(d.mean())} | [{fmt.format(lo)}, {fmt.format(hi)}] | {b} / {w} / {len(d) - b - w} (n={len(d)}) |")
    L.append("")
open(f"{D}/paired{TAG}.md", "w").write("\n".join(L)); print("\n".join(L))
