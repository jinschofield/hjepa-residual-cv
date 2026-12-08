"""Reverse-MDP feasibility (Oct 27): atomic pieces = K clusters of the level-2 macro-action latent u; routing = next piece from (state, goal).
usage: diag_router.py ENV ARM [ARM ...]   (level-1 TRAIN cache, fixed length-2 segments, consecutive along episodes)
Per arm and K in KS: (1) pieces: ground-truth reconstruction of each episode's cumulative agent displacement by chaining the cluster-mean
displacement along the expert's own piece sequence, R^2 on held-out episodes against the true cumulative displacement (how few pieces suffice);
(2) routing: held-out top-1 accuracy of an MLP predicting the next piece from [h_t, g] (g = the level-2 state at the episode end), against
chance, the Markov chain p(c_t | c_{t-1}), state only, goal only, and [h_t, g, c_{t-1}]; also the ground-truth displacement error of the
routed piece's mean against the true segment displacement.  Merges into results/diag/router.json."""
import json, os, sys, numpy as np, torch, torch.nn as nn, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = os.environ.get("PL_DEV", "cuda"); env, arms = sys.argv[1], sys.argv[2:]; KS = tuple(int(k) for k in os.environ.get("ROUTER_KS", "8 16 32 64").split()); FS = 5; L = 2; NEP = int(os.environ.get("ROUTER_EPS", 1500))
CACHE_TR = {"ant": "l1_train.pt", "pusht": "pusht_l1_train.pt", "cube": "cube_l1_train.pt"}; H5_TR = {"ant": "visual_antmaze_medium_explore_stitch_train.h5", "pusht": "pusht_expert_train.h5", "cube": "cube_single_expert_train.h5"}
vc = Cache(f"{H}/l3cache/{CACHE_TR[env]}", dev)
h5 = h5py.File(f"{H}/{H5_TR[env]}", "r"); ep_off = h5["ep_offset"][:]; ep_len = h5["ep_len"][:]
eps = sorted(vc.eps)[:NEP]; g = torch.Generator().manual_seed(0)
pos_all = torch.tensor(h5["xy"][:] if env == "ant" else (h5["proprio_effector_pos"][:] if env == "cube" else h5["state"][:][:, :2]), dtype=torch.float32)                      # agent position per frame
def episode_segments(e):
    """consecutive length-2 segments of episode e: (flat start indices into the cache, level-1 step k, frame t0, frame t1)"""
    T = vc.T2[e]; n = (T - 1) // L; ks = np.arange(n) * L; ok = (ks + L) * FS < ep_len[e]; ks = ks[ok]
    return vc.off[e] + torch.as_tensor(ks), ks, ep_off[e] + ks * FS, ep_off[e] + (ks + L) * FS
out = f"{H}/results/diag/router.json"
def kmeans(X, k, iters=60, seed=0):
    gk = torch.Generator().manual_seed(seed); Cc = X[torch.randperm(len(X), generator=gk)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(X, Cc).argmin(1)
        for j in range(k):
            m = a == j
            if m.any(): Cc[j] = X[m].mean(0)
    return Cc
def mlp_clf(X, y, Xt, k, hidden=256, epochs=int(os.environ.get("ROUTER_EPOCHS", 60))):
    torch.manual_seed(0); mu, sd = X.mean(0), X.std(0) + 1e-6
    f = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, k)).to(dev); opt = torch.optim.Adam(f.parameters(), 1e-3)
    Xn, yn = ((X - mu) / sd).to(dev), y.to(dev); bs = 512
    for ep in range(epochs):
        perm = torch.randperm(len(Xn), device=dev)
        for i in range(0, len(Xn), bs):
            idx = perm[i:i + bs]; loss = nn.functional.cross_entropy(f(Xn[idx]), yn[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return f(((Xt - mu) / sd).to(dev)).argmax(1).cpu()
rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    recs = []                                                                                 # per segment: episode, order, h, u, true displacement
    with torch.no_grad():
        for e in eps:
            starts, ks, t0, t1 = episode_segments(e)
            if len(ks) < 3: continue
            emb, act = vc.span(starts.to(dev), 1 + 3 * L); h, c, u = segment_states_and_actions(j, emb, act, torch.full((len(ks), 3), L, device=dev), d_max)
            D = pos_all[torch.as_tensor(t1)] - pos_all[torch.as_tensor(t0)]
            recs.append((e, h[:, 0].float().cpu(), u[:, 0].float().cpu(), D, h[-1, 1].float().cpu()))      # goal = level-2 state after the last segment
    ep_ids = np.array([r[0] for r in recs]); te_eps = set(np.random.default_rng(0).choice(ep_ids, len(ep_ids) // 5, replace=False))
    Htr = torch.cat([r[1] for r in recs if r[0] not in te_eps]); Utr = torch.cat([r[2] for r in recs if r[0] not in te_eps]); Dtr = torch.cat([r[3] for r in recs if r[0] not in te_eps])
    res = {"env": env, "n_episodes": len(recs), "n_segments_train": int(len(Utr)), "factored": bool(getattr(j, "factored", False))}
    for K in KS:
        Cc = kmeans(Utr, K); lab_tr = torch.cdist(Utr, Cc).argmin(1); mean_D = torch.stack([Dtr[lab_tr == k_].mean(0) if (lab_tr == k_).any() else Dtr.mean(0) for k_ in range(K)])
        # (1) pieces: chain the cluster means along each held-out episode's own piece sequence
        num = den = 0.0; Xs, ys, prevs, Hs, Gs = [], [], [], [], []
        for e, h, u, D, gg in recs:
            lab = torch.cdist(u, Cc).argmin(1); pred_cum = mean_D[lab].cumsum(0); true_cum = D.cumsum(0)
            if e in te_eps: num += ((pred_cum - true_cum) ** 2).sum().item(); den += ((true_cum - true_cum.mean(0)) ** 2).sum().item()
            n = len(lab); Hs.append(h[1:]); Gs.append(gg[None].expand(n - 1, -1)); ys.append(lab[1:]); prevs.append(lab[:-1]); Xs.append(torch.full((n - 1,), int(e)))
        res[f"k{K}:pieces_cum_r2"] = float(1 - num / den)
        # (2) routing
        Hs, Gs, ys, prevs, Xs = torch.cat(Hs), torch.cat(Gs), torch.cat(ys), torch.cat(prevs), torch.cat(Xs); te = torch.as_tensor(np.isin(Xs.numpy(), list(te_eps))); tr = ~te
        chance = float(torch.bincount(ys[tr], minlength=K).max() / tr.sum())
        T = torch.zeros(K, K); [T.index_put_((a, b), torch.ones(1), accumulate=True) for a, b in zip(prevs[tr].split(1), ys[tr].split(1))] if False else None
        T = torch.zeros(K, K, dtype=torch.float64); T.index_put_((prevs[tr], ys[tr]), torch.ones(int(tr.sum()), dtype=torch.float64), accumulate=True); chain_pred = T.argmax(1)[prevs[te]]
        acc = lambda p: float((p == ys[te]).float().mean())
        res[f"k{K}:route_chance"] = chance; res[f"k{K}:route_chain_prev_only"] = acc(chain_pred)
        onehot = torch.nn.functional.one_hot(prevs, K).float()
        for name, X in (("state", Hs), ("goal", Gs), ("state_goal", torch.cat([Hs, Gs], 1)), ("state_goal_prev", torch.cat([Hs, Gs, onehot], 1))):
            p = mlp_clf(X[tr], ys[tr], X[te], K); res[f"k{K}:route_{name}"] = acc(p)
            if name == "state_goal":
                # ground-truth quality of the routed piece: displacement error of its mean against the true segment displacement, relative to the true piece's mean
                Dte = torch.cat([r[3][1:] for r in recs if r[0] in te_eps]); res[f"k{K}:routed_piece_disp_err"] = float((mean_D[p] - Dte).norm(dim=1).mean()); res[f"k{K}:true_piece_disp_err"] = float((mean_D[ys[te]] - Dte).norm(dim=1).mean()); res[f"k{K}:mean_true_disp"] = float(Dte.norm(dim=1).mean())
        print(arm, K, {k_: round(v, 3) for k_, v in res.items() if k_.startswith(f"k{K}:")}, flush=True)
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep.setdefault(f"{env}/{arm}", {}).update(res); json.dump(rep, open(out, "w"), indent=1); print(arm, "saved", flush=True)   # merge: a rerun with other K keeps the earlier K
print("saved", out)
