"""P1.2 (Nov 19): train an ID-WM-style implicit-dynamics subgoal generator p(z_{t+delta} | z_t, delta) on a level-1 latent cache,
delta in 1..D_MAX blocks (5..5*D_MAX env actions), by conditional flow matching, and measure proposal quality on held-out starts:
  disp[delta]      mean ||g - z_t|| of samples vs mean ||z_{t+delta} - z_t|| of the data (does the generator respect the radius?)
  nn_data[delta]   mean distance from a sample to the nearest state the data actually visits from that start within delta blocks
  nn_truth[delta]  mean distance from a sample to the recorded z_{t+delta};  truth_cover[delta]: P(some sample within eps of z_{t+delta})
  manifold[delta]  mean distance from a sample to its nearest neighbour among 50k random cache states, relative to the same for true states
Writes <out>.pt and <out>.json.  Usage: train_gen.py <env> <train cache> <val cache> <out> [--dmax 8 --steps 20000 --M 64 --nfe 10]"""
import sys, os, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reach.data import LatentCache
from reach.cfm import CondFlow
ap = argparse.ArgumentParser(); ap.add_argument("env"); ap.add_argument("cache"); ap.add_argument("val_cache"); ap.add_argument("out")
ap.add_argument("--dmax", type=int, default=8); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--nfe", type=int, default=10); ap.add_argument("--M", type=int, default=64); ap.add_argument("--width", type=int, default=512); ap.add_argument("--depth", type=int, default=4); ap.add_argument("--val_starts", type=int, default=1000)
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
tr = LatentCache(a.cache, dev); va = LatentCache(a.val_cache, dev)
starts = {d: tr.window_starts(d + 1, step=1) for d in range(1, a.dmax + 1)}
model = CondFlow(tr.D, n_cond=1, n_out=1, width=a.width, depth=a.depth, n_delta=a.dmax, mean=tr.mean, std=tr.std).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
g = torch.Generator(device=dev); g.manual_seed(0); t0 = time.time()
print(f"{a.env}: D {tr.D}, windows per delta {[len(starts[d]) for d in starts]}", flush=True)
for it in range(a.steps):
    d = int(torch.randint(1, a.dmax + 1, (1,), generator=g, device=dev)); st = starts[d]; idx = torch.randint(len(st), (a.batch,), device=dev, generator=g)
    z0, zd, _ = tr.pair_windows(st[idx], d)
    loss = model.loss(zd[:, None], z0[:, None], torch.full((a.batch,), d, device=dev, dtype=torch.long)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if it % 1000 == 0 or it == a.steps - 1: print(f"  step {it}: loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
model.eval(); res = {"env": a.env, "dmax": a.dmax, "M": a.M, "nfe": a.nfe, "steps": a.steps}
pool = tr.emb[torch.randperm(len(tr.emb), generator=torch.Generator().manual_seed(0))[:50000].to(dev)].float()
def nn_dist(x, pool_):
    out = []
    for i in range(0, len(x), 4096): out.append(torch.cdist(x[i : i + 4096], pool_).min(1).values)
    return torch.cat(out)
with torch.no_grad():
    for d in range(1, a.dmax + 1):
        st = va.window_starts(d + 1, step=1, max_n=a.val_starts); z0, zd, between = va.pair_windows(st, d); B = len(st)
        S = model.sample(z0[:, None], a.M, nfe=a.nfe, delta=torch.full((B,), d, device=dev, dtype=torch.long), generator=g)[:, :, 0]   # (B, M, D)
        disp_s = (S - z0[:, None]).norm(dim=-1).mean(); disp_t = (zd - z0).norm(dim=-1).mean()
        nn_data = torch.cdist(S, between).min(-1).values.mean(); nn_truth = (S - zd[:, None]).norm(dim=-1)
        eps = float((between[:, -1] - between[:, -2]).norm(dim=-1).median()) if d > 1 else float((zd - z0).norm(dim=-1).median())
        man_s = nn_dist(S.reshape(-1, S.shape[-1]), pool).mean(); man_t = nn_dist(zd, pool).mean()
        res[f"delta{d}"] = {"disp_samples": float(disp_s), "disp_truth": float(disp_t), "nn_data": float(nn_data), "nn_truth": float(nn_truth.mean()), "nn_truth_min": float(nn_truth.min(1).values.mean()),
                            "truth_cover_eps": float((nn_truth.min(1).values < eps).float().mean()), "eps": eps, "manifold_samples": float(man_s), "manifold_truth": float(man_t), "n": int(B)}
        print(f"  delta {d}: " + json.dumps(res[f"delta{d}"]), flush=True)
torch.save({"state_dict": model.state_dict(), "args": vars(a), "D": tr.D}, a.out + ".pt"); json.dump(res, open(a.out + ".json", "w"), indent=1); print("saved", a.out)
