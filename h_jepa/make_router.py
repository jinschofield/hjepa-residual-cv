"""Reverse-MDP router (Oct 27): K pieces = k-means centroids of the level-2 macro-action latent u on the TRAIN cache; router = MLP from
[h_t, g] (level-2 state at the segment start, level-2 state at the episode end) to the next piece.  Saves ckpts/<env>/<arm>/seed42/router_k<K>.pt
for stable_worldmodel.solver.RouterSolver.   usage: make_router.py ENV ARM K"""
import os, sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = os.environ.get("PL_DEV", "cuda"); env, arm, K = sys.argv[1], sys.argv[2], int(sys.argv[3]); L = 2; NEP = int(os.environ.get("ROUTER_EPS", 3000))
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_train.pt', 'pusht': 'pusht_l1_train.pt', 'cube': 'cube_l1_train.pt'}[env] }", dev); eps = sorted(vc.eps)[:NEP]
m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
Hs, Gs, Us, Ns = [], [], [], []
with torch.no_grad():
    for e in eps:
        T = vc.T2[e]; n = (T - 1) // L
        if n < 3: continue
        starts = vc.off[e] + torch.arange(n, device=dev) * L; emb, act = vc.span(starts, 1 + 3 * L); h, c, u = segment_states_and_actions(j, emb, act, torch.full((n, 3), L, device=dev), d_max)
        h0 = h[:, 0].float(); Hs.append(h0.cpu()); Us.append(u[:, 0].float().cpu()); Gs.append(h[-1, 1].float().cpu()[None].expand(n, -1)); Ns.append(n)
Hs, Gs, Us = torch.cat(Hs), torch.cat(Gs), torch.cat(Us)
g = torch.Generator().manual_seed(0); C = Us[torch.randperm(len(Us), generator=g)[:K]].clone()
for _ in range(80):
    a = torch.cdist(Us, C).argmin(1)
    for k in range(K):
        if (a == k).any(): C[k] = Us[a == k].mean(0)
y = torch.cdist(Us, C).argmin(1); X = torch.cat([Hs, Gs], 1); mu, sd = X.mean(0), X.std(0) + 1e-6
torch.manual_seed(0); f = nn.Sequential(nn.Linear(X.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, K)).to(dev); opt = torch.optim.Adam(f.parameters(), 1e-3)
Xn, yn = ((X - mu) / sd).to(dev), y.to(dev); n_tr = int(0.9 * len(Xn)); perm0 = torch.randperm(len(Xn), generator=g); tr, te = perm0[:n_tr], perm0[n_tr:]
for ep in range(int(os.environ.get("ROUTER_EPOCHS", 60))):
    perm = tr[torch.randperm(len(tr))]
    for i in range(0, len(perm), 512):
        idx = perm[i:i + 512]; loss = nn.functional.cross_entropy(f(Xn[idx]), yn[idx]); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): acc = float((f(Xn[te]).argmax(1) == yn[te]).float().mean()); chance = float(torch.bincount(yn[tr], minlength=K).max() / len(tr))
out = f"{H}/ckpts/{env}/{arm}/seed42/router_k{K}.pt"
torch.save({"K": K, "centroids": C, "mu": mu, "sd": sd, "state_dict": {k: v.cpu() for k, v in f.state_dict().items()}, "in_dim": int(X.shape[1]), "hidden": 256, "val_acc": acc, "chance": chance, "n": int(len(X))}, out)
print(f"{env}/{arm} K={K}: {len(X)} segments from {len(Ns)} episodes; router held-out top-1 {acc:.3f} (chance {chance:.3f}); saved {out}", flush=True)
