"""Does gradient descent beat CEM because the latent cost is temporally smooth (narrow improving region, informative gradient)?
Offline, authors' 2-level model, same (start, goal) pairs (goal = 2 real macro-steps ahead).  Both optimisers on (i) the latent goal
cost and (ii) a spatial surrogate cost (decoded xy distance, ridge decoder from level-2 latents).  Reports final costs, CEM's
initial-population hit rate, and cost smoothness under small action perturbations."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from l3_cache import build_datasets, load_train_config
H = os.environ["HJEPA_HOME"]; dev = "cuda"; K = 2; D = 2; N = 800; ITS = 90
torch.manual_seed(0); np.random.seed(0)
m = torch.load(f"{H}/ckpts/ant/ant_hjepa_l2/seed42/ant_hjepa_l2_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j2 = m.get_level(2)
for p in m.parameters(): p.requires_grad_(False)
c1 = Cache(f"{H}/l3cache/l1_train.pt", dev)                       # level-1 streams of the TRAIN split (val level-1 cache not built); decoder fit on a held-out episode subset
# ---- segments at stride 2 from the level-1 streams (no duration embedding in the 2-level model)
def segs(emb1, act1, n):
    B = emb1.shape[0]; cum = torch.arange(0, n * D + 1, D, device=dev)
    states = emb1[:, cum]; h = j2.encoder.encode_info({"x": states}, key="x")["embed"].view(B, n + 1, -1)
    idx = (cum[:n, None] + torch.arange(D, device=dev)[None]); chunks = act1[:, idx.reshape(-1)].view(B, n, D, -1)
    latent = j2.action_encoder(chunks, torch.zeros(B, n, D, dtype=torch.bool, device=dev)); return h, latent
# ---- ridge decoder latent -> xy, fit on 300 episodes' even steps
cfg = load_train_config("ant_hjepa_l2"); train, val = build_datasets(cfg, H); fs = train.level1["frameskip"]
eps_dec = c1.eps[:300]; Z, XY = [], []
with torch.no_grad():
    for e in eps_dec:
        em, _ = c1.episode(e); T = em.shape[0]; raw = train._load_slice(e, 0, T * fs, frameskip=fs, apply_transform=False)["xy"]; xy = np.asarray(raw).reshape(-1, raw.shape[-1])[:T, :2]
        hh = j2.encoder.encode_info({"x": em[None, ::D]}, key="x")["embed"].view(-1, em.shape[-1]); Z.append(hh); XY.append(torch.tensor(xy[::D], device=dev, dtype=torch.float32))
Z = torch.cat(Z); XY = torch.cat(XY); Zb = torch.cat([Z, torch.ones(len(Z), 1, device=dev)], 1); W = torch.linalg.solve(Zb.T @ Zb + 1.0 * torch.eye(Zb.shape[1], device=dev), Zb.T @ XY)
dec = lambda h: torch.cat([h, torch.ones(*h.shape[:-1], 1, device=dev)], -1) @ W
r2 = 1 - ((dec(Z) - XY) ** 2).sum() / ((XY - XY.mean(0)) ** 2).sum(); print(f"xy decoder R2 {float(r2):.3f}", flush=True)
# ---- pairs from other episodes
pool = c1.eps[300:]; starts = []
for e in pool:
    T = c1.T2[e]
    for t in range(0, T - K * D - 1, 4): starts.append(c1.off[e] + t)
starts = torch.tensor(starts, device=dev); starts = starts[torch.randperm(len(starts), device=dev)[:N]]
emb1, act1 = c1.span(starts, K * D + 1)
with torch.no_grad(): h, a_true = segs(emb1, act1, K); goal = h[:, -1]; goal_xy = dec(goal); a_std = a_true.reshape(-1, 4).std(0); a_mean = a_true.reshape(-1, 4).mean(0)
def rollout(a):
    c = j2.action_embed(a); hist = h[:, :1]
    for k in range(K): p = j2.predict(hist[:, -3:], c[:, max(0, k - 2):k + 1])[:, -1:]; hist = torch.cat([hist, p], 1)
    return hist[:, -1]
costs = {"latent": lambda a: ((rollout(a) - goal) ** 2).mean(-1), "spatial_xy": lambda a: ((dec(rollout(a)) - goal_xy) ** 2).sum(-1)}
rep = {"decoder_r2": float(r2), "n_pairs": int(N)}
for name, cost in costs.items():
    with torch.no_grad(): c_true = cost(a_true); c_mean = cost(a_mean.expand_as(a_true))
    # GD (paper: AdamW lr 0.1, 90 its) from the mean action
    a = a_mean.expand_as(a_true).clone().requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.1)
    for it in range(ITS): l = cost(a).sum(); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): c_gd = cost(a)
    # CEM (paper: 200 samples, elite 0.1, 90 its): population around the mean with the action std
    with torch.no_grad():
        mu = a_mean.expand_as(a_true).clone(); sd = a_std.expand_as(a_true).clone(); S = 200; hit0 = None
        for it in range(ITS):
            pop = mu[None] + sd[None] * torch.randn(S, *mu.shape, device=dev)                      # (S, N, K, 4)
            cs = torch.stack([cost(pop[s]) for s in range(S)])                                   # (S, N)
            if it == 0: hit0 = (cs < c_mean[None]).float().mean(0)
            el = cs.topk(int(0.1 * S), dim=0, largest=False).indices                              # (E, N)
            sel = torch.gather(pop, 0, el[..., None, None].expand(-1, -1, K, 4)); mu = 0.5 * mu + 0.5 * sel.mean(0); sd = sel.std(0) + 1e-3
        c_cem = cost(mu)
        # smoothness: relative cost change under small perturbations of the true actions (0.1 std)
        pert = [((cost(a_true + 0.1 * a_std * torch.randn_like(a_true)) - c_true) / c_true.clamp(min=1e-8)).abs().mean() for _ in range(8)]
    rep[name] = dict(cost_true_actions=float(c_true.mean()), cost_mean_action=float(c_mean.mean()), cost_gd=float(c_gd.mean()), cost_cem=float(c_cem.mean()),
                     gd_over_true=float((c_gd / c_true.clamp(min=1e-8)).median()), cem_over_true=float((c_cem / c_true.clamp(min=1e-8)).median()),
                     cem_initial_hit_rate=float(hit0.mean()), frac_pairs_gd_beats_cem=float((c_gd < c_cem).float().mean()), smoothness_rel_change_at_0p1std=float(torch.stack(pert).mean()))
    print(name, json.dumps(rep[name]), flush=True)
json.dump(rep, open(f"{H}/results/diag/cem_vs_gd.json", "w"), indent=1); print("saved")
