"""Conditional mutual information between the next upper-level state and the macro-action, given the current state, estimated from a trained
level with a Gaussian approximation (Nov 13, user request).

For a window of three segments of the held length ending at step t, the level's predictor gives z^_{t+d} from (h_{t-2d}, h_{t-d}, h_t) and the
three macro-actions. We hold the history fixed, swap the LAST macro-action for K-1 macro-actions taken from other windows of the same length,
and measure how much the prediction moves: V_i(t) = Var_k[ z^_i ] per latent dimension. With the residual variance sigma_i^2 of the true-action
prediction over the whole pass as the noise floor,
    CMI_hat(t) = 1/2 * sum_i log(1 + V_i(t) / sigma_i^2)    [nats]
is the Gaussian conditional mutual information I(Z_{t+d}; A_t | Z_t) that the model expresses. Low CMI = the model's prediction barely
depends on the action there (the dynamics are action-insensitive, or the model has not learned the dependence).

Usage: diag_cmi.py <env> <run name or ckpt path> <cache .pt> <out prefix> [--level 2] [--held 2] [--K 8] [--stride 2] [--max_eps N]
Writes <out>.pt = {episode: {"cmi": T2 floats (NaN where undefined), "effect": sum_i V_i, "resid": squared residual}} (the score-source format
of train_l3.py), <out>.json with summaries, and <out>_heatmap.png."""
import sys, os, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from models.jepa import segment_states_and_actions
ap = argparse.ArgumentParser(); ap.add_argument("env"); ap.add_argument("run"); ap.add_argument("cache"); ap.add_argument("out")
ap.add_argument("--level", type=int, default=2); ap.add_argument("--held", type=int, default=2); ap.add_argument("--K", type=int, default=8); ap.add_argument("--stride", type=int, default=2)
ap.add_argument("--max_eps", type=int, default=None); ap.add_argument("--batch", type=int, default=2048); ap.add_argument("--device", default=None)
a = ap.parse_args(); H = os.environ.get("HJEPA_HOME", "/scratch/js16012/hjepa_home"); dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu"); torch.manual_seed(0)
ck = a.run if a.run.endswith(".ckpt") else f"{H}/ckpts/{a.env}/{a.run}/seed42/{a.run}_object.ckpt"
m = torch.load(ck, map_location="cpu", weights_only=False).to(dev).eval(); jepa = m.get_level(a.level); d_max = int(getattr(jepa, "seg_d_max", a.held))
cache = Cache(a.cache, dev)
eps = cache.eps[: a.max_eps] if a.max_eps else cache.eps
hist = 3; d = a.held; span = (hist + 1) * d + 1   # four segments: three of history and the predicted one
# windows: (episode, start s) such that the window of 3 segments + 1 fits; the window's "current state" is step t = s + 2d
items = [(e, s) for e in eps for s in range(0, cache.T2[e] - span + 1, a.stride)]
starts = torch.tensor([cache.off[e] + s for e, s in items], device=dev, dtype=torch.long)
print(f"{a.env} {os.path.basename(ck)}: {len(eps)} episodes, {len(items)} windows, held {d}, K {a.K}", flush=True)
seg = torch.full((a.batch, hist + 1), d, device=dev, dtype=torch.long)
resid_sq = None; n_res = 0; V_all = []; R_all = []
g = torch.Generator(device=dev); g.manual_seed(0)
with torch.no_grad():
    for i in range(0, len(starts), a.batch):
        st = starts[i : i + a.batch]; B = len(st); emb, act = cache.span(st, span)
        h, c, _ = segment_states_and_actions(jepa, emb, act, seg[:B], d_max)
        base = jepa.predict(h[:, :hist], c[:, :hist])[:, hist - 1].float()                 # prediction of h_{t+d} with the true last action
        tgt = h[:, hist].float(); r = (base - tgt) ** 2; R_all.append(r.sum(-1).cpu())
        resid_sq = r.sum(0) if resid_sq is None else resid_sq + r.sum(0); n_res += B
        preds = [base]
        for k in range(a.K - 1):                                                            # swap the last macro-action for another window's
            perm = torch.randperm(B, device=dev, generator=g); c2 = c.clone(); c2[:, hist - 1] = c[perm, hist - 1]
            preds.append(jepa.predict(h[:, :hist], c2[:, :hist])[:, hist - 1].float())
        P = torch.stack(preds, 0); V_all.append(P.var(0, unbiased=False).cpu())             # (B, D) action-driven variance per dimension
        if (i // a.batch) % 50 == 0: print(f"  {i}/{len(starts)}", flush=True)
sigma2 = (resid_sq / n_res).cpu()                                                            # (D,) residual variance per dimension
V = torch.cat(V_all); R = torch.cat(R_all)
cmi = 0.5 * torch.log1p(V / sigma2.clamp_min(1e-8)).sum(-1).numpy(); effect = V.sum(-1).numpy(); resid = R.numpy()
out = {}
for e in eps: out[int(e)] = {"cmi": np.full(cache.T2[e], np.nan, dtype=np.float32), "effect": np.full(cache.T2[e], np.nan, dtype=np.float32), "resid": np.full(cache.T2[e], np.nan, dtype=np.float32)}
for (e, s), v, ef, rs in zip(items, cmi, effect, resid): t = s + 2 * d; out[int(e)]["cmi"][t] = v; out[int(e)]["effect"][t] = ef; out[int(e)]["resid"][t] = rs
torch.save(out, a.out + ".pt")
# summaries: overall, by relative position in the episode (deciles), and the correlation between CMI and the residual
pos = np.array([(s + 2 * d) / max(1, cache.T2[e] - 1) for e, s in items]); dec = np.minimum((pos * 10).astype(int), 9)
summary = {"env": a.env, "ckpt": ck, "held": d, "K": a.K, "n_windows": int(len(items)), "n_episodes": len(eps), "sigma2_sum": float(sigma2.sum()),
           "cmi_mean": float(np.mean(cmi)), "cmi_median": float(np.median(cmi)), "cmi_p10": float(np.percentile(cmi, 10)), "cmi_p90": float(np.percentile(cmi, 90)),
           "cmi_by_decile": [float(np.mean(cmi[dec == k])) if np.any(dec == k) else None for k in range(10)],
           "resid_mean": float(np.mean(resid)), "corr_cmi_resid": float(np.corrcoef(cmi, resid)[0, 1]), "share_low_cmi_below_half_median": float(np.mean(cmi < 0.5 * np.median(cmi)))}
json.dump(summary, open(a.out + ".json", "w"), indent=1); print(json.dumps({k: v for k, v in summary.items() if k not in ("cmi_by_decile",)}), flush=True)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(0); pick = rng.choice(len(eps), size=min(150, len(eps)), replace=False); rows = []
    for j in pick:
        e = eps[j]; T = cache.T2[e]; row = np.full(200, np.nan); x = out[int(e)]["cmi"]; idx = np.linspace(0, T - 1, 200).astype(int); row = x[idx]; rows.append(row)
    M = np.array(rows); fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [2, 1]})
    im = ax[0].imshow(M, aspect="auto", cmap="viridis", vmin=np.nanpercentile(M, 2), vmax=np.nanpercentile(M, 98)); plt.colorbar(im, ax=ax[0], label="conditional MI (nats)")
    ax[0].set_xlabel("position in episode (resampled to 200 columns)"); ax[0].set_ylabel("episode (150 random)"); ax[0].set_title(f"{a.env}: conditional MI I(Z_t+d ; A_t | Z_t) along the episodes, {os.path.basename(ck)}", loc="left", fontsize=9)
    ax[1].plot(range(10), summary["cmi_by_decile"], marker="o"); ax[1].set_xlabel("decile of episode time"); ax[1].set_ylabel("mean conditional MI (nats)"); ax[1].set_title("by position in the episode", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(a.out + "_heatmap.png", dpi=160, bbox_inches="tight"); print("saved", a.out + "_heatmap.png")
except Exception as ex: print("heatmap skipped:", repr(ex))
