"""Nov 29: the waypoint check, rebuilt.  CPU only.  Does the top-level search hand down a first waypoint that lies on the real path?
Fixes over diag_halluc check C: test states and the pool of real states come from DIFFERENT episodes; distances, not squared distances;
every waypoint is scored, not only the first; and a regime with the planner's own horizon and goal distance per environment.
Regimes (K planned top-level actions, goal = real state D segments ahead, terminal cost only, as the planner):
  m2  K=2 D=2      m4  K=4 D=4      plan  K=planner horizon, D=evaluation goal offset (ant 9/3, fourroom 12/6, pusht 8/8, cube 2/2)
Per regime, for the search's plan and for the real actions:
  w1_off_true    |waypoint 1 - true state 1 segment ahead| / |real first move|            (m2, m4)
  wall_off_true  the same averaged over all intermediate waypoints k=1..K-1               (m2, m4)
  w1_off_path    distance from waypoint 1 to the nearest real state on the path start..goal / |real first move|
  w1_offstates   distance from waypoint 1 to the nearest real state of OTHER episodes / typical spacing of those states
  w1_progress    share of the start-to-goal distance that waypoint 1 removes
  w1_size        |waypoint 1 - start| / |real first move|
  cost           final imagined distance to the goal / start distance
Usage: diag_waypoint.py <env> <outfile tag> <arm> [<arm> ...]   (WP_CACHE, WP_CKENV override the cache and the checkpoint directory)"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0)
KD = {"ant": (9, 3), "fourroom": (12, 6), "pusht": (8, 8), "cube": (2, 2), "droid": (4, 4), "humanoid": (9, 3), "scene": (2, 2), "reacher": (2, 3)}[env]
if os.environ.get("WP_KD"): KD = tuple(int(x) for x in os.environ["WP_KD"].replace("x", ",").split(","))   # Dec 5: another plan regime, e.g. 2,8 = Scene at 80 steps
NSEG = max(4, KD[1])
cpath = os.environ.get("WP_CACHE") or f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_train.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt', 'droid': 'droid_l1_val.pt', 'humanoid': 'humanoid_l1_val.pt', 'scene': 'scene_l1_val.pt'}.get(env, env + '_l1_val.pt') }"
vc = Cache(cpath, "cpu"); ckenv = os.environ.get("WP_CKENV", env); N = int(os.environ.get("WP_N", 192)); S = 16
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[:3000]
n_test = max(8, len(eps) // 3); test_eps, pool_eps = eps[:n_test], eps[n_test:]
def items(ep_list, per_ep, cap):
    out = []
    for e in ep_list:
        T = vc.T2[e]; ks = np.arange(0, T - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(per_ep, len(ks)), replace=False): out.append(vc.off[e] + int(k))
    out = np.array(out); rng.shuffle(out); return torch.as_tensor(out[:cap], dtype=torch.long)
st_test = items(test_eps, max(1, int(np.ceil(N / len(test_eps)))), N); st_pool = items(pool_eps, max(1, int(np.ceil(4096 / len(pool_eps)))), 4096)
out = f"{H}/results/diag/waypoint_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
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
        hT, aT = encode(st_test); hP, aP = encode(st_pool); n = hT.shape[0]; ix = torch.arange(n)
        pool = hP.reshape(-1, hP.shape[-1]); pool = pool[torch.randperm(pool.shape[0])[:12000]]; codes = aP.reshape(-1, aP.shape[-1])
        lo, hi = codes.quantile(0.02, 0), codes.quantile(0.98, 0); spacing = float(nn_dist(pool[:1024], pool, skip_self=True).median())
        cspace = float(nn_dist(codes[:1024], codes, skip_self=True).median()); h0 = hT[:, 0]; mv1 = (hT[:, 1] - h0).norm(dim=1).clamp_min(1e-6)
        r = {"n": int(n), "test_episodes": len(test_eps), "pool_episodes": len(pool_eps), "spacing": spacing, "real_first_move": float(mv1.median()),
             "real_state_offstates": float((nn_dist(hT[:, 1], pool) / spacing).median())}
        def rollout(a_):                                                                  # a_ (B, K, L) -> states (B, K, D)
            hs, cur = [], h0.repeat_interleave(a_.shape[0] // n, 0)
            for k in range(a_.shape[1]): cur = step(cur, a_[:, k]); hs.append(cur)
            return torch.stack(hs, 1)
        def score(way, K, D):                                                             # way (n, K, D_) imagined states after each action
            g = hT[:, D]; d0 = (h0 - g).norm(dim=1).clamp_min(1e-6); w1 = way[:, 0]; path = hT[:, : D + 1]
            s = {"w1_off_path": (torch.cdist(w1[:, None], path)[:, 0].min(1).values / mv1), "w1_offstates": nn_dist(w1, pool) / spacing,
                 "w1_progress": (d0 - (w1 - g).norm(dim=1)) / d0, "w1_size": (w1 - h0).norm(dim=1) / mv1, "cost": (way[:, -1] - g).norm(dim=1) / d0}
            if K == D:
                s["w1_off_true"] = (w1 - hT[:, 1]).norm(dim=1) / mv1
                if K > 1: s["wall_off_true"] = torch.stack([(way[:, k] - hT[:, k + 1]).norm(dim=1) / (hT[:, k + 1] - hT[:, k]).norm(dim=1).clamp_min(1e-6) for k in range(K - 1)], 1).mean(1)
            return {k: {"median": float(v.median()), "mean": float(v.mean())} for k, v in s.items()}
        regimes = {"m2": (2, 2), "m4": (4, 4), "plan": KD}
        for name, (K, D) in regimes.items():
            g = hT[:, D]; d0sq = ((h0 - g) ** 2).sum(-1).clamp_min(1e-12)
            gen = torch.Generator().manual_seed(0); a = (lo + (hi - lo) * torch.rand(n * S, K, codes.shape[1], generator=gen)).requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.1)
            gg = g[:, None].expand(-1, S, -1).reshape(n * S, -1); dd = d0sq[:, None].expand(-1, S).reshape(-1)
            for _ in range(90):
                c = ((rollout(a)[:, -1] - gg) ** 2).sum(-1) / dd; opt.zero_grad(); c.sum().backward(); opt.step()
                with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
            with torch.no_grad():
                way = rollout(a); c = (((way[:, -1] - gg) ** 2).sum(-1) / dd).view(n, S); b = c.argmin(1); wb = way.view(n, S, K, -1)[ix, b]; ab = a.detach().view(n, S, K, -1)[ix, b]
                r[name] = {"K": K, "D": D, "search": score(wb, K, D), "plan_code_dist": float((nn_dist(ab[:, 0], codes) / max(cspace, 1e-9)).median())}
                if K == D: r[name]["real"] = score(rollout(aT[:, :K]), K, D)
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1)
        print("saved", arm, {k: round(r[k]["search"]["w1_off_path"]["median"], 3) for k in regimes}, {k: round(r[k]["search"]["w1_offstates"]["median"], 2) for k in regimes}, flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-700:], flush=True)
print("done", flush=True)
