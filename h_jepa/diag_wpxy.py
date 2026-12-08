"""Nov 29: the waypoint and composition checks of AntMaze in POSITION units.  A ridge read-out of the ant's xy from the level-2 state
(fitted on other episodes) turns every imagined state into a position, so errors count only the part of the state that the task uses.
  probe_r2          how well xy is read from real states of held-out episodes
  real1_xy          real action, 1 step: |xy(imagined) - xy(true)| / typical real xy move
  real4_end_xy      real 4 actions rolled out: end position error / typical real xy move        (composition of real actions)
  real4_len_ratio   xy path length of that imagined rollout / true xy path length
  s4_way_xy         4-step search to the true state 4 ahead: waypoints' xy off the true xy, mean over the 3 waypoints / typical move
  s4_w1_xy          the first waypoint only
  s4_end_xy         end position error of the search's plan / typical move
  s4_len_ratio      xy path length of the search's plan / true xy path length          (1 = as direct as the real path; >1 = detours)
  plan_*            planner regime (9 actions, goal 3 ahead): first waypoint's progress to the goal in xy (share of the start distance removed),
                    its step size / typical move, the plan's xy path length / start-to-goal xy distance
Usage: diag_wpxy.py <tag> <arm> ..."""
import json, os, sys, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; tag, arms = sys.argv[1], sys.argv[2:]; torch.manual_seed(0); NSEG = 4; N = int(os.environ.get("WP_N", 128)); S = 16
vc = Cache(f"{H}/l3cache/l1_val.pt", "cpu"); f = h5py.File(f"{H}/visual_antmaze_medium_stitch_val.h5", "r"); XY = torch.tensor(f["xy"][:], dtype=torch.float32); EP_OFF = f["ep_offset"][:]; EP_LEN = f["ep_len"][:]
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
it_test = items(test_eps, max(1, int(np.ceil(N / len(test_eps)))), N); it_pool = items(pool_eps, max(1, int(np.ceil(4096 / len(pool_eps)))), 4096)
st = lambda it: torch.as_tensor([vc.off[e] + k for e, k in it], dtype=torch.long); xyT, xyP = xy_of(it_test), xy_of(it_pool)
out = f"{H}/results/diag/wpxy_ant_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/ant/{arm}/seed42/{arm}_object.ckpt"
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
        hT, aT = encode(st(it_test)); hP, aP = encode(st(it_pool)); n = hT.shape[0]; ix = torch.arange(n); h0 = hT[:, 0]
        X = hP.reshape(-1, hP.shape[-1]); Y = xyP.reshape(-1, 2); mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1)
        A_ = Xs.T @ Xs + 10.0 * torch.eye(Xs.shape[1]); Wp = torch.linalg.solve(A_, Xs.T @ Y)
        pos = lambda h: torch.cat([(h - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ Wp
        pT = pos(hT); r = {"n": int(n), "probe_r2": float(1 - ((pT - xyT) ** 2).sum() / ((xyT - xyT.mean((0, 1))) ** 2).sum())}
        mv = (xyT[:, 1:] - xyT[:, :-1]).norm(dim=-1); typ = float(mv.median()); r["typical_xy_move"] = typ; true_len = mv.sum(1).clamp_min(0.25 * typ)
        codes = aP.reshape(-1, aP.shape[-1]); lo, hi = codes.quantile(0.02, 0), codes.quantile(0.98, 0)
        def rollout(a_):
            hs, cur = [], h0.repeat_interleave(a_.shape[0] // n, 0)
            for k in range(a_.shape[1]): cur = step(cur, a_[:, k]); hs.append(cur)
            return torch.stack(hs, 1)
        def search(K, D):
            g = hT[:, D]; d0 = ((h0 - g) ** 2).sum(-1); d0 = torch.maximum(d0, 0.25 * d0.median()); gen = torch.Generator().manual_seed(0)
            a = (lo + (hi - lo) * torch.rand(n * S, K, codes.shape[1], generator=gen)).requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.1)
            gg = g.repeat_interleave(S, 0); dd = d0.repeat_interleave(S, 0)
            for _ in range(90):
                c = ((rollout(a)[:, -1] - gg) ** 2).sum(-1) / dd; opt.zero_grad(); c.sum().backward(); opt.step()
                with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
            with torch.no_grad(): w = rollout(a); c = (((w[:, -1] - gg) ** 2).sum(-1) / dd).view(n, S); return w.view(n, S, K, -1)[ix, c.argmin(1)]
        md = lambda v: float(v.median())
        with torch.no_grad():
            wr = pos(rollout(aT)); path_r = torch.cat([xyT[:, :1], wr], 1)
            r["real1_xy"] = md((wr[:, 0] - xyT[:, 1]).norm(dim=-1) / typ); r["real4_end_xy"] = md((wr[:, 3] - xyT[:, 4]).norm(dim=-1) / typ)
            r["real4_way_xy"] = md((wr[:, :3] - xyT[:, 1:4]).norm(dim=-1).mean(1) / typ); r["real4_len_ratio"] = md((path_r[:, 1:] - path_r[:, :-1]).norm(dim=-1).sum(1) / true_len)
        ws = pos(search(4, 4)); path_s = torch.cat([xyT[:, :1], ws], 1)
        r["s4_way_xy"] = md((ws[:, :3] - xyT[:, 1:4]).norm(dim=-1).mean(1) / typ); r["s4_w1_xy"] = md((ws[:, 0] - xyT[:, 1]).norm(dim=-1) / typ); r["s4_end_xy"] = md((ws[:, 3] - xyT[:, 4]).norm(dim=-1) / typ)
        r["s4_len_ratio"] = md((path_s[:, 1:] - path_s[:, :-1]).norm(dim=-1).sum(1) / true_len)
        wp = pos(search(9, 3)); gxy = xyT[:, 3]; d0xy = (xyT[:, 0] - gxy).norm(dim=-1).clamp_min(0.5 * typ); path_p = torch.cat([xyT[:, :1], wp], 1)
        r["plan_w1_progress_xy"] = md((d0xy - (wp[:, 0] - gxy).norm(dim=-1)) / d0xy); r["plan_w1_step_xy"] = md((wp[:, 0] - xyT[:, 0]).norm(dim=-1) / typ)
        r["plan_len_over_direct"] = md((path_p[:, 1:] - path_p[:, :-1]).norm(dim=-1).sum(1) / d0xy); r["plan_end_xy"] = md((wp[:, -1] - gxy).norm(dim=-1) / typ)
        r["plan_closest_xy"] = md((wp - gxy[:, None]).norm(dim=-1).min(1).values / typ); r["true_w1_progress_xy"] = md((d0xy - (xyT[:, 1] - gxy).norm(dim=-1)) / d0xy)
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print("saved", arm, {k: round(v, 3) for k, v in r.items()}, flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-600:], flush=True)
print("done", flush=True)
