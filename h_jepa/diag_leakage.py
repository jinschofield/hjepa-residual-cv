"""State leakage into the macro-action latent (Oct 26 Q14 info probe 1).  usage: diag_leakage.py ENV ARM [ARM ...]
From the level-1 TRAIN cache: segments of fixed length 2; u = the 4-d macro-action latent of the first segment, h = the level-2 embedding at its start,
D = the displacement over the segment.  Held-out R^2 (episodes split 80/20) of ridge and MLP regressions: u -> h (does the action latent encode the state?),
u -> D (how much of the displacement the action alone predicts on real pairs), h -> D, [h,u] -> D, and the additive f(u)+g(h) -> D (no interaction).
R^2 is 1 - SSE/SST summed over dims; a Gaussian lower bound on mutual information is -0.5 log(1 - R^2) per effective dim.  Shuffled-u control reported.
Merges into results/diag/leakage.json."""
import json, os, sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = os.environ.get("PL_DEV", "cuda"); env, arms = sys.argv[1], sys.argv[2:]; NMAX = int(os.environ.get("LEAK_N", 30000))
vc = Cache(f"{H}/l3cache/{'l1_train.pt' if env == 'ant' else 'pusht_l1_train.pt'}", dev); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
starts, lens = table_items(vt, vc, 1 + 3 * 2); g = torch.Generator().manual_seed(0); sel = torch.randperm(starts.numel(), generator=g)[:NMAX]; starts, lens = starts[sel], lens[sel]
offs = torch.tensor(sorted(vc.off.values())); ep_of = torch.searchsorted(offs, starts.cpu(), right=True) - 1; eps_u = ep_of.unique(); te_eps = eps_u[torch.randperm(len(eps_u), generator=g)[: len(eps_u) // 5]]
test = torch.isin(ep_of, te_eps); out = f"{H}/results/diag/leakage.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
def r2(pred, y): return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
def ridge(X, Y, Xt, lam=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1); Xts = torch.cat([(Xt - mu) / sd, torch.ones(len(Xt), 1)], 1)
    W = torch.linalg.solve(Xs.T @ Xs + lam * torch.eye(Xs.shape[1]), Xs.T @ Y); return Xts @ W
def mlp(X, Y, Xt, hidden=256, epochs=int(os.environ.get("LEAK_EPOCHS", 300)), additive=None):
    torch.manual_seed(0); mu, sd = X.mean(0), X.std(0) + 1e-6; ym, ys = Y.mean(0), Y.std(0) + 1e-6
    def net(i): return nn.Sequential(nn.Linear(i, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, Y.shape[1]))
    if additive is None: f = net(X.shape[1]); fwd = lambda x: f(x); params = f.parameters()
    else:
        k = additive; f, gnet = net(k), net(X.shape[1] - k); fwd = lambda x: f(x[:, :k]) + gnet(x[:, k:]); params = list(f.parameters()) + list(gnet.parameters())
    opt = torch.optim.Adam(params, 1e-3); Xn, Yn = (X - mu) / sd, (Y - ym) / ys; bs = 512
    for ep in range(epochs):
        perm = torch.randperm(len(Xn))
        for i in range(0, len(Xn), bs):
            idx = perm[i:i + bs]; loss = ((fwd(Xn[idx]) - Yn[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return fwd((Xt - mu) / sd) * ys + ym
for arm in arms:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    hs, us = [], []
    with torch.no_grad():
        for i in range(0, starts.numel(), 2048):
            emb, act = vc.span(starts[i:i + 2048], 1 + 3 * 2); h, c, u = segment_states_and_actions(j, emb, act, lens[i:i + 2048], d_max); hs.append(h[:, :2].float().cpu()); us.append(u[:, 0].float().cpu())
    h = torch.cat(hs); u = torch.cat(us); h0, D = h[:, 0], h[:, 1] - h[:, 0]; tr, te = ~test, test
    r = {"env": env, "n_train": int(tr.sum()), "n_test": int(te.sum()), "factored": bool(getattr(j, "factored", False))}
    r["u_to_h_ridge"] = r2(ridge(u[tr], h0[tr], u[te]), h0[te]); r["u_to_h_mlp"] = r2(mlp(u[tr], h0[tr], u[te]), h0[te])
    ush = u[torch.randperm(len(u), generator=g)]; r["u_shuffled_to_h_mlp"] = r2(mlp(ush[tr], h0[tr], ush[te]), h0[te])
    r["u_to_D_ridge"] = r2(ridge(u[tr], D[tr], u[te]), D[te]); r["u_to_D_mlp"] = r2(mlp(u[tr], D[tr], u[te]), D[te])
    r["h_to_D_mlp"] = r2(mlp(h0[tr], D[tr], h0[te]), D[te]); hu = torch.cat([u, h0], 1)
    r["hu_to_D_mlp"] = r2(mlp(hu[tr], D[tr], hu[te]), D[te]); r["additive_fu_plus_gh_to_D_mlp"] = r2(mlp(hu[tr], D[tr], hu[te], additive=4), D[te])
    r["interaction_share_real_pairs"] = r["hu_to_D_mlp"] - r["additive_fu_plus_gh_to_D_mlp"]
    rep[f"{env}/{arm}"] = r; print(f"{env}/{arm}", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True); os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(out, "w"), indent=1)
os.makedirs(f"{H}/results/diag", exist_ok=True); prev = json.load(open(out)) if os.path.exists(out) else {}; prev.update(rep); json.dump(prev, open(out, "w"), indent=1); print("saved (merged)")
