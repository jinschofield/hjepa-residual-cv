"""Nov 30: why does the residual change DROID planning?  From the saved plans (planned and recorded actions per clip): per clip and run,
the position error and what it is made of.  Paired by clip between model families; bootstrap over the 16 clips."""
import glob, json, os, re, numpy as np, torch
R = "/scratch/js16012/hjepa_home/results/droid"; FAM = {"fixed stride": "droid_l2o_fixed3_idm", "length loss": "droid_l2o_rand_uni_idm", "residual": "droid_l2o_fact_uni_resid_idm", "bypass": "droid_l2o_fact_uni_lam0_idm"}
def clip(pl, gt, grasp):
    P, G = pl[:, :3].sum(0), gt[:, :3].sum(0); nP, nG = P.norm().item(), G.norm().item(); cos = float((P @ G) / (nP * nG + 1e-9))
    sp, sg = pl[:, :3].norm(dim=1), gt[:, :3].norm(dim=1)
    d = dict(ate_xyz=(P - G).abs().sum().item(), err_l2=(P - G).norm().item(), mag_ratio=nP / (nG + 1e-9), cos=cos, mag_term=abs(nP - nG), dir_term=float(np.sqrt(max(0.0, 2 * nP * nG * (1 - cos)))),
             path_ratio=sp.sum().item() / (sg.sum().item() + 1e-9), step_ratio=sp.mean().item() / (sg.mean().item() + 1e-9), straight_plan=nP / (sp.sum().item() + 1e-9), straight_gt=nG / (sg.sum().item() + 1e-9),
             jitter_plan=(pl[1:, :3] - pl[:-1, :3]).norm(dim=1).mean().item(), jitter_gt=(gt[1:, :3] - gt[:-1, :3]).norm(dim=1).mean().item(), pair_xyz=(pl[:, :3] - gt[:, :3]).abs().sum().item(),
             ate_ori=(pl[:, 3:6].sum(0) - gt[:, 3:6].sum(0)).abs().sum().item(), ate_grip=(pl[:, 6:].sum(0) - gt[:, 6:].sum(0)).abs().sum().item(), gt_dist=nG, K=int(pl.shape[0]))
    if grasp is not None and 0 < int(grasp) < pl.shape[0]:
        g = int(grasp); d["ate_reach"] = (pl[:g, :3].sum(0) - gt[:g, :3].sum(0)).abs().sum().item(); d["ate_transport"] = (pl[g:, :3].sum(0) - gt[g:, :3].sum(0)).abs().sum().item()
    return d
D = {}
for fam, base in FAM.items():
    for ts in ["", "_ts43", "_ts44"]:
        for p in (1, 2, 3):
            for f in glob.glob(f"{R}/{base}{ts}_fd3/droid_l2/p{p}/ep_*/actions.pt"):
                k = int(re.search(r"ep_(\d+)", f).group(1)); a = torch.load(f, map_location="cpu", weights_only=False)
                D.setdefault(fam, {}).setdefault(k, []).append(clip(a["planned"].float(), a["gt"].float(), a.get("grasp_pos")))
keys = ["ate_xyz", "err_l2", "mag_term", "dir_term", "mag_ratio", "cos", "path_ratio", "step_ratio", "straight_plan", "straight_gt", "jitter_plan", "jitter_gt", "pair_xyz", "ate_reach", "ate_transport", "ate_ori", "ate_grip", "gt_dist"]
M = {fam: {k: {q: float(np.mean([r[q] for r in v if q in r])) if any(q in r for r in v) else np.nan for q in keys} for k, v in d.items()} for fam, d in D.items()}
print("runs per clip:", {fam: sorted(set(len(v) for v in d.values())) for fam, d in D.items()}, "| clips:", {fam: len(d) for fam, d in D.items()})
print(f"{'':14s}" + "".join(f"{q:>14s}" for q in keys))
for fam in M: print(f"{fam:14s}" + "".join(f"{np.nanmean([M[fam][k][q] for k in M[fam]]):14.3f}" for q in keys))
rng = np.random.default_rng(0)
def paired(a, b, q):
    ks = sorted(set(M[a]) & set(M[b])); d = np.array([M[b][k][q] - M[a][k][q] for k in ks]); d = d[~np.isnan(d)]
    bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return d.mean(), lo, hi, int((d < 0).sum()), len(d)
for a, b in [("length loss", "residual"), ("fixed stride", "length loss"), ("fixed stride", "residual"), ("bypass", "residual")]:
    print(f"== {b} minus {a}, paired over clips (mean, 95% interval, clips where it is lower)")
    for q in ["ate_xyz", "err_l2", "mag_term", "dir_term", "mag_ratio", "cos", "path_ratio", "step_ratio", "straight_plan", "jitter_plan", "pair_xyz", "ate_reach", "ate_transport", "ate_ori", "ate_grip"]:
        m, lo, hi, nl, n = paired(a, b, q); print(f"   {q:14s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  lower in {nl}/{n}" + ("  *" if lo > 0 or hi < 0 else ""))
# per clip: does the gain go with how much the no-residual plan over-moves?
ks = sorted(set(M["length loss"]) & set(M["residual"])); gain = np.array([M["length loss"][k]["ate_xyz"] - M["residual"][k]["ate_xyz"] for k in ks])
for q in ["mag_ratio", "path_ratio", "cos", "gt_dist", "jitter_plan"]:
    x = np.array([M["length loss"][k][q] for k in ks]); print(f"per clip: corr(gain from the residual, {q} of the plan without it) = {np.corrcoef(x, gain)[0, 1]:+.2f}")
json.dump({"M": {f: {str(k): v for k, v in d.items()} for f, d in M.items()}}, open("/scratch/js16012/hjepa_home/results/diag/droid_why.json", "w"))
