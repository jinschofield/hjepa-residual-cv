"""Nov 29: the waypoint check on FAR, TYPICAL and ALL held-out training windows, every environment, in the top level's state space.
No positions and no evaluation data: a window is 4 top-level steps; far = top 10 percent by the real distance between its first and last state,
typical = 40th to 60th percentile, all = a random sample.  The search gets 4 actions (the time the real trip took), terminal cost only.
  W      waypoints off the true states, mean over the 3 intermediate waypoints, each / the size of the real move at that step (median over windows)
  Wn     the same with one normaliser per set: / the median real move of the set
  left   distance from the imagined end to the goal / start distance: median, mean, and the share of windows with more than half left
Usage: diag_wpfar.py <env> <tag> <arm> ..."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0)
NSEG = 4
cpath = os.environ.get("WP_CACHE") or f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_train.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }"
vc = Cache(cpath, "cpu"); ckenv = os.environ.get("WP_CKENV", env); N = int(os.environ.get("WP_N", 192)); S = 16
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[:3000]
n_test = max(8, len(eps) // 3); test_eps, pool_eps = eps[:n_test], eps[n_test:]
def items(ep_list, per_ep, cap):
    out = []
    for e in ep_list:
        T = vc.T2[e]; ks = np.arange(0, T - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(per_ep, len(ks)), replace=False): out.append(vc.off[e] + int(k))
    out = np.array(out); rng.shuffle(out); return torch.as_tensor(out[:cap], dtype=torch.long)
NSEG = 4; st_cand = items(test_eps, 16, 40000); st_pool = items(pool_eps, max(1, int(np.ceil(4096 / len(pool_eps)))), 4096)
out = f"{H}/results/diag/wpfar_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
def nn_dist(X, P, skip_self=False):
    d = []
    for k in range(0, X.shape[0], 512):
        D_ = torch.cdist(X[k:k + 512], P)
        if skip_self: D_[D_ < 1e-9] = float("inf")
        d.append(D_.min(1).values)
    return torch.cat(d)
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{ckenv}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        for p in m.parameters(): p.requires_grad_(False)
        dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
        def step(h, a):
            e_ = j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur_emb)[:, 0]
            return e_ if not fact else j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), e_[:, None])[:, 0]
        def encode(st):
            e2, a2 = vc.span(st, 2 * NSEG + 2)
            with torch.no_grad(): h, _, lat = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max)
            return h.float(), lat.float()
        hC, aC = encode(st_cand); hP, aP = encode(st_pool); codes = aP.reshape(-1, aP.shape[-1]); lo, hi = codes.quantile(0.02, 0), codes.quantile(0.98, 0)
        net = (hC[:, 4] - hC[:, 0]).norm(dim=1); order = torch.argsort(net); nC = len(order); gsel = torch.Generator().manual_seed(1)
        pick = lambda ix_: ix_[torch.randperm(len(ix_), generator=gsel)[:N]]
        sets = {"far": pick(order[int(0.9 * nC):]), "typical": pick(order[int(0.4 * nC):int(0.6 * nC)]), "all": pick(order)}; r = {"candidates": int(nC)}
        for sname, sel_ in sets.items():
            hT = hC[sel_]; n = hT.shape[0]; ix = torch.arange(n); h0 = hT[:, 0]; g = hT[:, 4]; mvs = (hT[:, 1:5] - hT[:, :4]).norm(dim=-1); typ = float(mvs.median())
            d0 = ((h0 - g) ** 2).sum(-1); d0c = torch.maximum(d0, 0.25 * d0.median()); gen = torch.Generator().manual_seed(0)
            def rollout(a_):
                hs, cur = [], h0.repeat_interleave(a_.shape[0] // n, 0)
                for k in range(a_.shape[1]): cur = step(cur, a_[:, k]); hs.append(cur)
                return torch.stack(hs, 1)
            a = (lo + (hi - lo) * torch.rand(n * S, 4, codes.shape[1], generator=gen)).requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.1)
            gg = g.repeat_interleave(S, 0); dd = d0c.repeat_interleave(S, 0)
            for _ in range(90):
                c = ((rollout(a)[:, -1] - gg) ** 2).sum(-1) / dd; opt.zero_grad(); c.sum().backward(); opt.step()
                with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
            with torch.no_grad():
                w = rollout(a); c = (((w[:, -1] - gg) ** 2).sum(-1) / dd).view(n, S); wb = w.view(n, S, 4, -1)[ix, c.argmin(1)]
                off = (wb[:, :3] - hT[:, 1:4]).norm(dim=-1); left = (wb[:, -1] - g).norm(dim=-1) / d0.sqrt().clamp_min(1e-6)
                wr = rollout(aC[sel_][:, :4]); offr = (wr[:, :3] - hT[:, 1:4]).norm(dim=-1)
                r[sname] = {"n": int(n), "net_move": float(net[sel_].median()), "typical_move": typ,
                            "W": float((off / torch.maximum(mvs[:, :3], 0.5 * mvs[:, :3].median())).mean(1).median()), "Wn": float((off.mean(1) / typ).median()), "Wn_mean": float((off.mean(1) / typ).mean()),
                            "left_median": float(left.median()), "left_mean": float(left.mean()), "left_share_over_half": float((left > 0.5).float().mean()),
                            "real_Wn": float((offr.mean(1) / typ).median()), "real_left": float(((wr[:, -1] - g).norm(dim=-1) / d0.sqrt().clamp_min(1e-6)).median())}
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1)
        print("saved", arm, {s_: (round(q_["Wn"], 3), round(q_["left_mean"], 3)) for s_, q_ in r.items() if isinstance(q_, dict)}, flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-700:], flush=True)
print("done", flush=True)
