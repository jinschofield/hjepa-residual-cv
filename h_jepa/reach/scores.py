"""Per-step waypoint scores for the scoring rule (Nov 20): how useful is state z_t as a higher-level waypoint?  Written as
<out>.pt = {episode: float32 (T,) scores, NaN where undefined}, the score-file format read by train_l3 --mode score.

  reach      honest reachability: minus the flow low level's predicted shortfall of landing on z_t when the recorded actions of the
             last `d` blocks are executed from z_{t-d} (mean over N samples of ||z_hat_t - z_t||^2, negated): states the executor
             reliably arrives at score high.  Uses the flow predictor (cfm_<env>.pt) with history 3 and the recorded action embeddings.
  branch     branching: mean per-dimension variance of N sampled futures d blocks ahead of z_t under the recorded actions (decision
             points, where the future is least determined, score high).
  detreach   the same shortfall measured with the authors' deterministic level-1 predictor (the overconfident signal, as a control).
Usage: scores.py <env> <l1 ckpt run> <cache .pt> <flow ckpt> <out prefix> [--d 2 --N 8 --nfe 4 --max_eps N]"""
import sys, os, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reach.data import LatentCache
from reach.planner import _load_flow
ap = argparse.ArgumentParser(); ap.add_argument("env"); ap.add_argument("run"); ap.add_argument("cache"); ap.add_argument("flow"); ap.add_argument("out")
ap.add_argument("--d", type=int, default=2); ap.add_argument("--N", type=int, default=8); ap.add_argument("--nfe", type=int, default=4); ap.add_argument("--max_eps", type=int, default=None); ap.add_argument("--batch", type=int, default=512)
a = ap.parse_args(); HJ = os.environ.get("HJEPA_HOME", "/scratch/js16012/hjepa_home"); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
cache = LatentCache(a.cache, dev); flow, fa = _load_flow(a.flow, dev); K, Hh = fa["K"], fa["H"]
m = torch.load(f"{HJ}/ckpts/{a.env}/{a.run}/seed42/{a.run}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j1 = m.get_level(1)
eps = cache.eps[: a.max_eps] if a.max_eps else cache.eps; d = a.d; span = Hh + K
# windows start at s; the scored state is z_{s+Hh-1+d} (d blocks after the last history state); the flow predicts K blocks from the history
items = [(e, s) for e in eps for s in range(0, cache.T[e] - span + 1)]
starts = torch.tensor([cache.off[e] + s for e, s in items], device=dev, dtype=torch.long)
reach = {e: np.full(cache.T[e], np.nan, np.float32) for e in eps}; branch = {e: np.full(cache.T[e], np.nan, np.float32) for e in eps}; detr = {e: np.full(cache.T[e], np.nan, np.float32) for e in eps}
g = torch.Generator(device=dev); g.manual_seed(0); R, Bv, Dv = [], [], []
with torch.no_grad():
    for i in range(0, len(starts), a.batch):
        hist, acts, fut, hacts = cache.predictor_windows(starts[i : i + a.batch], Hh, K, with_hist_acts=True)
        S = flow.sample(torch.cat([hist, acts], 1), a.N, nfe=a.nfe, generator=g)                          # (B, N, K, D)
        tgt = fut[:, d - 1]; R.append(-((S[:, :, d - 1] - tgt[:, None]) ** 2).sum(-1).mean(1).cpu()); Bv.append(S[:, :, d - 1].var(1).mean(-1).cpu())
        ctx = hist[:, -1:]; A = acts[:, :1]; p = None
        for k in range(d):
            p = j1.predict(ctx, A)[:, -1].float(); ctx = p[:, None]
            if k + 1 < d: A = acts[:, k + 1 : k + 2]
        Dv.append(-((p - tgt) ** 2).sum(-1).cpu())
R, Bv, Dv = torch.cat(R).numpy(), torch.cat(Bv).numpy(), torch.cat(Dv).numpy()
for (e, s), r, b, dd in zip(items, R, Bv, Dv): t = s + Hh - 1 + d; reach[e][t] = r; branch[e][t] = b; detr[e][t] = dd
for name, sc in (("reach", reach), ("branch", branch), ("detreach", detr)): torch.save({int(e): v for e, v in sc.items()}, f"{a.out}_{name}.pt")
print(f"{a.env}: {len(items)} windows; reach mean {np.nanmean(R):.2f} sd {np.nanstd(R):.2f}; branch mean {np.nanmean(Bv):.4f}; det mean {np.nanmean(Dv):.2f}; saved {a.out}_{{reach,branch,detreach}}.pt")
