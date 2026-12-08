"""P1.1 (Nov 19): train an Epic-style conditional flow-matching low-level predictor on a level-1 latent cache and measure its calibration
against the authors' deterministic level-1 predictor on held-out windows.
  p(z_{t+1..t+K} | z_{t-H+1..t}, a_{t..t+K-1}),  H = 3 history latents, K = 5 blocks (25 env actions), as EpicWorldModel.
Metrics (val windows, N samples each):  det_err[k] = ||z_hat_k - z_k||^2 of the deterministic predictor rolled autoregressively with
history 1 (the deployed setting) and with history 3;  mean_err[k] = error of the sample mean;  sample_err[k] = mean error of a single
sample;  best_err[k] = error of the closest sample (oracle);  coverage[k] = P(closest sample within eps of the truth), eps = median
det_err[1];  spread[k] = mean per-dimension variance across samples;  spearman(spread[k], det_err[k]) = does the spread predict the
deterministic model's error (calibration).  Writes <out>.pt (model) and <out>.json.
Usage: train_cfm.py <env> <l1 ckpt run> <train cache> <val cache> <out> [--K 5 --H 3 --steps 20000 --batch 256 --lr 3e-4 --nfe 10 --N 16]"""
import sys, os, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reach.data import LatentCache
from reach.cfm import CondFlow
ap = argparse.ArgumentParser(); ap.add_argument("env"); ap.add_argument("run"); ap.add_argument("cache"); ap.add_argument("val_cache"); ap.add_argument("out")
ap.add_argument("--K", type=int, default=5); ap.add_argument("--H", type=int, default=3); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--nfe", type=int, default=10); ap.add_argument("--N", type=int, default=16); ap.add_argument("--width", type=int, default=512); ap.add_argument("--depth", type=int, default=4)
ap.add_argument("--val_windows", type=int, default=4000); ap.add_argument("--resume", default=None)
a = ap.parse_args(); HJ = os.environ.get("HJEPA_HOME", "/scratch/js16012/hjepa_home"); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
tr = LatentCache(a.cache, dev); va = LatentCache(a.val_cache, dev); span = a.H + a.K
st_tr = tr.window_starts(span, step=1); st_va = va.window_starts(span, step=1, max_n=a.val_windows)
model = CondFlow(tr.D, n_cond=a.H + a.K, n_out=a.K, width=a.width, depth=a.depth, mean=tr.mean, std=tr.std).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
print(f"{a.env}: {len(st_tr)} train windows, {len(st_va)} val windows, D {tr.D}, params {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)
g = torch.Generator(device=dev); g.manual_seed(0); t0 = time.time()
for it in range(a.steps):
    idx = torch.randint(len(st_tr), (a.batch,), device=dev, generator=g); hist, acts, fut = tr.predictor_windows(st_tr[idx], a.H, a.K)
    loss = model.loss(fut, torch.cat([hist, acts], 1)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if it % 1000 == 0 or it == a.steps - 1: print(f"  step {it}: loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
model.eval()
# deterministic baseline: the authors' level-1 predictor on the same windows, autoregressive, history 1 (deployed) and 3
m = torch.load(f"{HJ}/ckpts/{a.env}/{a.run}/seed42/{a.run}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j1 = m.get_level(1)
def det_rollout(hist, acts, hist_acts, HS):
    """hist (B, H, D) true history, acts (B, K, D) actions from the last history state on, hist_acts (B, H-1, D) the actions between history
    states: predictions z_hat_{t+1..t+K}, each from the last HS (state, action) pairs, true history first and then the model's own predictions."""
    ctx = hist.clone(); A = torch.cat([hist_acts, acts[:, :1]], 1); preds = []
    with torch.no_grad():
        for k in range(acts.shape[1]):
            p = j1.predict(ctx[:, -HS:], A[:, -HS:])[:, -1]; preds.append(p); ctx = torch.cat([ctx, p[:, None]], 1)
            if k + 1 < acts.shape[1]: A = torch.cat([A, acts[:, k + 1 : k + 2]], 1)
    return torch.stack(preds, 1)
res = {"env": a.env, "K": a.K, "H": a.H, "N": a.N, "nfe": a.nfe, "steps": a.steps, "n_val": int(len(st_va))}
DET1, DET3, MEAN, SAMP, BEST, SPREAD = [], [], [], [], [], []
with torch.no_grad():
    for i in range(0, len(st_va), 256):
        hist, acts, fut, hacts = va.predictor_windows(st_va[i : i + 256], a.H, a.K, with_hist_acts=True)
        d1 = ((det_rollout(hist, acts, hacts, 1) - fut) ** 2).sum(-1); d3 = ((det_rollout(hist, acts, hacts, min(3, a.H)) - fut) ** 2).sum(-1)
        S = model.sample(torch.cat([hist, acts], 1), a.N, nfe=a.nfe, generator=g)                     # (B, N, K, D)
        err = ((S - fut[:, None]) ** 2).sum(-1)                                                         # (B, N, K)
        DET1.append(d1.cpu()); DET3.append(d3.cpu()); MEAN.append(((S.mean(1) - fut) ** 2).sum(-1).cpu()); SAMP.append(err.mean(1).cpu()); BEST.append(err.min(1).values.cpu()); SPREAD.append(S.var(1).mean(-1).cpu())
DET1, DET3, MEAN, SAMP, BEST, SPREAD = (torch.cat(x) for x in (DET1, DET3, MEAN, SAMP, BEST, SPREAD))
eps2 = float(DET1[:, 0].median())
from scipy.stats import spearmanr
for k in range(a.K):
    res[f"k{k+1}"] = {"det_err_h1": float(DET1[:, k].mean()), "det_err_h3": float(DET3[:, k].mean()), "mean_err": float(MEAN[:, k].mean()), "sample_err": float(SAMP[:, k].mean()), "best_err": float(BEST[:, k].mean()),
                      "coverage_eps_det1": float((BEST[:, k] < eps2).float().mean()), "det1_within_eps": float((DET1[:, k] < eps2).float().mean()),
                      "spread": float(SPREAD[:, k].mean()), "spearman_spread_vs_det_err": float(spearmanr(SPREAD[:, k].numpy(), DET1[:, k].numpy())[0]),
                      "spearman_spread_vs_mean_err": float(spearmanr(SPREAD[:, k].numpy(), MEAN[:, k].numpy())[0])}
res["eps2_median_det_err_k1"] = eps2; res["state_var_total"] = float(va.emb.float().var(0).sum())
torch.save({"state_dict": model.state_dict(), "args": vars(a), "D": tr.D}, a.out + ".pt"); json.dump(res, open(a.out + ".json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k.startswith("k")}, indent=0)); print("saved", a.out)
