"""p_reached_q as in tmp/reach/p1_3_reachability_valid.json (diag_ambition / analyse.py rule): per planning call, ratio = mean sq. distance
(next call's real level-2 latent, this call's first imagined waypoint w1) / mean sq. distance (w1, this call's real latent); reached if ratio < 0.25.
Calls without a next call in the same task are dropped. Paired-by-task bootstrap of the difference residual - plain (10k)."""
import glob, json, os, numpy as np, torch
R = "/scratch/js16012/tmp/bypass/hijack/runs"; SW = "/scratch/js16012/hjepa_vision_demo/runs/sweep_valid"
def arm(root):
    out = {}
    for d in sorted(glob.glob(f"{root}/t*")):
        w = sorted(glob.glob(f"{d}/wplog/*.pt"))
        if not w: continue
        wl = torch.load(w[-1], weights_only=False); r = []
        for a, b in zip(wl[:-1], wl[1:]):
            w1 = a.get("w1", a["wall"][1] if "wall" in a and len(a["wall"]) > 1 else None)
            if w1 is None: continue
            o, w1, o2 = a["o"].reshape(-1).float(), w1.reshape(-1).float(), b["o"].reshape(-1).float()
            pred = float(((w1 - o) ** 2).mean()); real = float(((o2 - w1) ** 2).mean()); r.append(real / max(pred, 1e-8))
        out[int(d[-2:])] = np.array(r)
    return out
A = {"plain": arm(f"{R}/l2o_fixed2_fd2"), "residual": arm(f"{R}/l2o_fact_fixed2_resid_fd2"), "plain_sweep": arm(SW), "plain_snapexec": arm(f"{R}/l2o_fixed2_fd2_snap")}
res = {}
for k, T in A.items():
    allr = np.concatenate(list(T.values())); res[k] = dict(tasks=len(T), calls=len(allr), p_reached_q=float((allr < 0.25).mean()), p_half=float((allr < 0.5).mean()), p_farther=float((allr > 1).mean()), median_ratio=float(np.median(allr)))
    print(k, res[k])
P, Q = A["plain"], A["residual"]; ts = sorted(set(P) & set(Q))
d = np.array([(Q[t] < 0.25).mean() - (P[t] < 0.25).mean() for t in ts]); rng = np.random.default_rng(0)
bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
res["paired_resid_minus_plain"] = dict(tasks=len(ts), mean_diff_of_task_shares=float(d.mean()), ci95=[float(lo), float(hi)], resid_better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()))
print(res["paired_resid_minus_plain"]); json.dump(res, open("/scratch/js16012/hjepa_talks/cv_thu/hijack/reach_q_full.json", "w"), indent=1)
