"""Merge refine_sensitivity shards -> per-episode standardised scores for the sampler (+ summary stats and correlations).
Writes <out>/refine_scores.pt: {ep: {z_disagree, z_sens_rank, z_sens_top1, z_e1 (density-rule window z), raw arrays}} and refine_summary.json."""
import argparse, glob, json, numpy as np, torch
def zscore(v, lo=-3, hi=3):
    fin = np.isfinite(v); mu, sd = v[fin].mean(), v[fin].std() + 1e-8; return np.clip(np.where(fin, (v - mu) / sd, 0.0), lo, hi).astype(np.float32), float(mu), float(sd)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--d_max", type=int, default=3); a = ap.parse_args()
    per = {}
    for f in sorted(glob.glob(f"{a.dir}/refine_shard*.pt")): per.update(torch.load(f, map_location="cpu", weights_only=False))
    eps = sorted(per); print("episodes", len(eps))
    keys = ["disagree", "e_coarse", "e_refined", "sens_rank", "sens_top1"]
    flat = {k: np.concatenate([per[e][k] for e in eps]) for k in keys}
    # the density rule's own signal: standardised log mean level-1 error over the next d_max steps
    w_all = []
    for e in eps:
        e1 = per[e]["e1"]; T = len(e1); w = np.full(T, np.nan, dtype=np.float32)
        for t in range(T - 1):
            seg = e1[t + 1 : t + 1 + a.d_max]; seg = seg[np.isfinite(seg)]
            if len(seg): w[t] = np.log(seg.mean() + 1e-8)
        per[e]["w_e1"] = w; w_all.append(w)
    flat["w_e1"] = np.concatenate(w_all)
    # log-transform heavy-tailed scores before standardising (disagree, errors); rank scores stay linear
    out = {}; stats = {}
    for k in ("disagree", "e_coarse", "e_refined"):
        z, mu, sd = zscore(np.log(flat[k] + 1e-8)); out[f"z_{k}"] = z; stats[k] = dict(log_mu=mu, log_sd=sd, median=float(np.nanmedian(flat[k])), p90=float(np.nanpercentile(flat[k][np.isfinite(flat[k])], 90)))
    for k in ("sens_rank", "sens_top1", "w_e1"):
        z, mu, sd = zscore(flat[k]); out[f"z_{k}"] = z; stats[k] = dict(mu=mu, sd=sd, median=float(np.nanmedian(flat[k])))
    out["z_e1"] = out.pop("z_w_e1")
    fin = np.all([np.isfinite(flat[k]) for k in flat], 0); names = list(out); M = np.corrcoef(np.stack([out[n][fin] for n in names])); corr = {names[i]: {names[j]: round(float(M[i, j]), 3) for j in range(len(names))} for i in range(len(names))}
    # refined vs coarse accuracy: share of steps where the composed refinement is MORE accurate than the coarse step
    better = float(np.mean(flat["e_refined"][fin] < flat["e_coarse"][fin]))
    summary = dict(n_steps=int(fin.sum()), stats=stats, corr=corr, share_refined_more_accurate=better, mean_e_coarse=float(np.nanmean(flat["e_coarse"])), mean_e_refined=float(np.nanmean(flat["e_refined"])), mean_sens_top1=float(np.nanmean(flat["sens_top1"])))
    json.dump(summary, open(f"{a.dir}/refine_summary.json", "w"), indent=1); print(json.dumps(summary, indent=1)[:3000])
    o = 0; scores = {}
    for e in eps:
        T = len(per[e]["disagree"]); d = {k: out[k][o : o + T] for k in out}; d.update({k: per[e][k] for k in keys + ["e1", "w_e1"]}); scores[e] = d; o += T
    torch.save(scores, f"{a.dir}/refine_scores.pt"); print("saved", f"{a.dir}/refine_scores.pt")
if __name__ == "__main__": main()
