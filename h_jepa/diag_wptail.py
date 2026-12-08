"""Nov 29: reach and waypoint realism on the FAR tail of held-out training data, against TYPICAL windows, in position units.
Windows of 4 top-level steps are sorted by how far the agent really travelled (net xy displacement).  far = top 10 percent, typical = 40th to 60th percentile.
For each set, with the planner's search (terminal cost only) at the planner's horizon K (ant 9, fourroom 12) and at K = 4, goal = true state 4 steps ahead:
  reach_lat    distance left from the imagined end to the goal / start distance, in the top level's state space   (the on-task measure)
  reach_xy     the same in position
  way_xy       waypoints off the true positions, mean over the 3 intermediate waypoints / typical move of the set  (K = 4 only)
  w1_prog_xy   share of the start-to-goal distance that the first waypoint removes, in position
  real4_xy     end position error of the 4 REAL actions rolled out / typical move of the set
Usage: diag_wptail.py <env> <tag> <arm> ..."""
import json, os, sys, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0); NSEG = 4; N = int(os.environ.get("WP_N", 128)); S = 16
CF = {"ant": ("l1_val.pt", "visual_antmaze_medium_stitch_val.h5", 9), "fourroom": ("fourroom_l1_val.pt", "fourroom_tp35_d1_val.h5", 12)}[env]; KP = CF[2]
vc = Cache(f"{H}/l3cache/{CF[0]}", "cpu"); f = h5py.File(f"{H}/{CF[1]}", "r"); XY = torch.tensor(f["xy"][:], dtype=torch.float32); EP_OFF = f["ep_offset"][:]; EP_LEN = f["ep_len"][:]
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[:3000]; n_test = max(8, len(eps) // 3); test_eps, pool_eps = eps[:n_test], eps[n_test:]
def items(ep_list, per_ep, cap):
    out = []
    for e in ep_list:
        ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(per_ep, len(ks)), replace=False): out.append((e, int(k)))
    rng.shuffle(out); out = out[:cap]; return out
def xy_of(it):                                                                           # (n, NSEG + 1, 2) true positions at the boundaries
    o = []
    for e, k in it:
        fs = EP_LEN[e] // vc.T2[e]; o.append(XY[torch.as_tensor(EP_OFF[e] + (k + 2 * np.arange(NSEG + 1)) * fs)])
    return torch.stack(o)
cand = items(test_eps, 12, 60000); xyC = xy_of(cand); net = (xyC[:, 4] - xyC[:, 0]).norm(dim=-1); order = torch.argsort(net); nC = len(cand)
far_ix = order[int(0.9 * nC):]; far_ix = far_ix[torch.randperm(len(far_ix))[:N]]; typ_ix = order[int(0.4 * nC):int(0.6 * nC)]; typ_ix = typ_ix[torch.randperm(len(typ_ix))[:N]]
SETS = {"far": [cand[i] for i in far_ix.tolist()], "typical": [cand[i] for i in typ_ix.tolist()]}
it_pool = items(pool_eps, max(1, int(np.ceil(4096 / len(pool_eps)))), 4096)
st = lambda it: torch.as_tensor([vc.off[e] + k for e, k in it], dtype=torch.long); xyP = xy_of(it_pool)
print("net xy displacement over 4 steps: far median", float(net[far_ix].median()), "typical median", float(net[typ_ix].median()), "candidates", nC, flush=True)
out = f"{H}/results/diag/wptail_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        for p in m.parameters(): p.requires_grad_(False)
        dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
        def step(h, a):
            e_ = j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur_emb)[:, 0]
            return e_ if not fact else j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), e_[:, None])[:, 0]
        def encode(s_):
            e2, a2 = vc.span(s_, 2 * NSEG + 2)
            with torch.no_grad(): h, _, lat = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max)
            return h.float(), lat.float()
        hP, aP = encode(st(it_pool)); X = hP.reshape(-1, hP.shape[-1]); Y = xyP.reshape(-1, 2); mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1)
        A_ = Xs.T @ Xs + 10.0 * torch.eye(Xs.shape[1]); Wp = torch.linalg.solve(A_, Xs.T @ Y)
        pos = lambda h: torch.cat([(h - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ Wp
        codes = aP.reshape(-1, aP.shape[-1]); lo, hi = codes.quantile(0.02, 0), codes.quantile(0.98, 0); md = lambda v: float(v.median()); r = {}
        for sname, its in SETS.items():
            hT, aT = encode(st(its)); xyT = xy_of(its); n = hT.shape[0]; ix = torch.arange(n); h0 = hT[:, 0]; pT = pos(hT)
            q = {"n": int(n), "probe_r2": float(1 - ((pT - xyT) ** 2).sum() / ((xyT - xyT.mean((0, 1))) ** 2).sum())}
            mv = (xyT[:, 1:5] - xyT[:, :4]).norm(dim=-1); typ = float(mv.median()); q["typical_xy_move"] = typ; g = hT[:, 4]; gxy = xyT[:, 4]
            d0l = (h0 - g).norm(dim=-1).clamp_min(1e-6); d0xy = (xyT[:, 0] - gxy).norm(dim=-1).clamp_min(0.25 * typ)
            def rollout(a_):
                hs, cur = [], h0.repeat_interleave(a_.shape[0] // n, 0)
                for k in range(a_.shape[1]): cur = step(cur, a_[:, k]); hs.append(cur)
                return torch.stack(hs, 1)
            def search(K):
                d0 = ((h0 - g) ** 2).sum(-1); d0 = torch.maximum(d0, 0.25 * d0.median()); gen = torch.Generator().manual_seed(0)
                a = (lo + (hi - lo) * torch.rand(n * S, K, codes.shape[1], generator=gen)).requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.1)
                gg = g.repeat_interleave(S, 0); dd = d0.repeat_interleave(S, 0)
                for _ in range(90):
                    c = ((rollout(a)[:, -1] - gg) ** 2).sum(-1) / dd; opt.zero_grad(); c.sum().backward(); opt.step()
                    with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
                with torch.no_grad(): w = rollout(a); c = (((w[:, -1] - gg) ** 2).sum(-1) / dd).view(n, S); return w.view(n, S, K, -1)[ix, c.argmin(1)]
            with torch.no_grad(): wr = rollout(aT[:, :4]); q["real4_xy"] = md((pos(wr)[:, 3] - gxy).norm(dim=-1) / typ); q["real4_lat"] = md((wr[:, 3] - g).norm(dim=-1) / d0l)
            for K in (4, KP):
                w = search(K); wx = pos(w); t = f"k{K}"
                q[t + "_reach_lat"] = md((w[:, -1] - g).norm(dim=-1) / d0l); q[t + "_reach_xy"] = md((wx[:, -1] - gxy).norm(dim=-1) / d0xy)
                q[t + "_w1_prog_xy"] = md((d0xy - (wx[:, 0] - gxy).norm(dim=-1)) / d0xy); q[t + "_w1_step_xy"] = md((wx[:, 0] - xyT[:, 0]).norm(dim=-1) / typ)
                q[t + "_closest_xy"] = md((wx - gxy[:, None]).norm(dim=-1).min(1).values / d0xy)
                if K == 4: q["way_xy"] = md((wx[:, :3] - xyT[:, 1:4]).norm(dim=-1).mean(1) / typ); q["way_lat"] = md(((w[:, :3] - hT[:, 1:4]).norm(dim=-1) / (hT[:, 1:4] - hT[:, :3]).norm(dim=-1).clamp_min(1e-6)).mean(1))
            r[sname] = q
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print("saved", arm, {s_: {k: round(v, 3) for k, v in q_.items() if k in ("probe_r2", "k4_reach_lat", f"k{KP}_reach_lat", f"k{KP}_reach_xy", "way_xy", "real4_xy")} for s_, q_ in r.items()}, flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-600:], flush=True)
print("done", flush=True)
