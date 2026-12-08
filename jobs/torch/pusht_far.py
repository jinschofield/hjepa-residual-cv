"""Dec 1: Push-T. (1) On the existing 50 tasks (goal 75 steps ahead): are the further tasks solved more often with the three changes?  (2) nothing else; the far-goal task files are written by the generator."""
import torch, numpy as np, yaml, glob, re
from scipy.stats import spearmanr
H = "/scratch/js16012/hjepa_home"; d = torch.load("/scratch/js16012/H-JEPA_official/h_jepa/assets/eval_trajs/pusht/goal_offset_75_val.pt", map_location="cpu", weights_only=False)["data"]
st = [np.asarray(t["state"], np.float32) for t in d]; print("tasks", len(st), "state dims", st[0].shape, "first state", np.round(st[0][0], 1), "last", np.round(st[0][-1], 1))
blk = np.array([np.linalg.norm(s[-1, 2:4] - s[0, 2:4]) for s in st]); ang = np.array([abs(((s[-1, 4] - s[0, 4] + np.pi) % (2 * np.pi)) - np.pi) for s in st]); agt = np.array([np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1).sum() for s in st])
print("block move: median %.1f (min %.1f, max %.1f) | block turn median %.2f rad | agent path median %.0f" % (np.median(blk), blk.min(), blk.max(), np.median(ang), np.median(agt)))
ARMS = [("plain", "pusht_l2o_fixed2"), ("residual", "pusht_l2o_fact_fixed2_resid"), ("length loss", "pusht_l2o_rand_uni"), ("all three", "pusht_l2o_fact_uni_resid")]
def per_task(base):
    v = []
    for ts in ["", "_ts43", "_ts44"]:
        for f in glob.glob(f"{H}/results/{base}{ts}_fd2/pusht_l2_seg/p4[234]/metrics.yaml"):
            s = yaml.safe_load(open(f)).get("episode_successes")
            if s and len(s) == len(st): v.append(np.asarray(s, float))
    return (np.mean(v, 0), len(v)) if v else (None, 0)
P = {}
for nm, base in ARMS:
    p, n = per_task(base); P[nm] = p; print(f"{nm:12s} runs {n} | mean success {100 * p.mean():.1f}" if p is not None else f"{nm} missing")
for label, x in [("block move", blk), ("block turn", ang), ("agent path", agt), ("block move + 50 x turn", blk + 50 * ang)]:
    far = x > np.median(x); print(f"== tasks split at the median of {label}:  near half | far half")
    for nm in P:
        if P[nm] is not None: print(f"   {nm:12s} {100 * P[nm][~far].mean():5.1f} | {100 * P[nm][far].mean():5.1f}")
    for nm in ["residual", "length loss", "all three"]:
        if P[nm] is not None: g = P[nm] - P["plain"]; print(f"   gain of {nm:11s} over plain: near {100 * g[~far].mean():+5.1f}, far {100 * g[far].mean():+5.1f} | rank correlation of the gain with {label}: {spearmanr(x, g)[0]:+.2f} (p {spearmanr(x, g)[1]:.2f})")
