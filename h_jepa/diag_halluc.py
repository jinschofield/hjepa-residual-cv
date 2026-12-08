"""Hallucination checks of the level-2 action against the real data (Nov 27)."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; dev = "cpu"; env = sys.argv[1]; arms = sys.argv[2:]
G = int(os.environ.get("BP_GRID", 9)); N = int(os.environ.get("BP_N", 96)); torch.manual_seed(0)
vc = Cache(os.environ.get("BP_CACHE") or f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", dev); n_steps = {e: vc.T2[e] for e in vc.eps}
tab = BoundaryTable.random_lengths(n_steps, {2: 1.0}, 123)
out = f"{H}/results/diag/{os.environ.get('BP_OUT', 'bypass.json')}"


# Nov 27: does the top level hallucinate for actions that are not real, judged against the real data?  CPU only.
#   A  imagined next states for 5 kinds of action: is the imagined MOVE one that really happens from nearby states, is the imagined STATE near real states, how large is the move
#   B  each action dimension: the model's effect of dimension d against the effect of d in the real data (linear fit of the real move on the action code)
#   C  a 2-step search like the planner's (AdamW, box clip): does the plan it prefers pass through real states, and near the real path?
out = f"{H}/results/diag/halluc_{env}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
def nn_dist(X, P, chunk=512, skip_self=False):
    d = []
    for k in range(0, X.shape[0], chunk):
        D_ = torch.cdist(X[k:k + chunk], P)
        if skip_self: D_[D_ < 1e-9] = float("inf")
        d.append(D_.min(1).values)
    return torch.cat(d)
for arm in arms:
    if f"{env}/{arm}" in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        for p in m.parameters(): p.requires_grad_(False)
        dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
        def step(h, a):
            eps = j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur_emb)[:, 0]
            if not fact: return eps
            return j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), eps[:, None])[:, 0]
        starts, lens = table_items(tab, vc, 3 * 2 + 2); rng = np.random.default_rng(0); g = torch.Generator().manual_seed(0)
        big = torch.as_tensor(rng.choice(starts.numel(), min(4096, starts.numel()), replace=False)); e2, a2 = vc.span(starts[big], 3 * 2 + 2)
        with torch.no_grad():
            hB, _, latB = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], 3), 2, dtype=torch.long), d_max)
        P0, P1, P2, A0, A1 = hB[:, 0].float(), hB[:, 1].float(), hB[:, 2].float(), latB[:, 0].float(), latB[:, 1].float()      # real states, next states, real codes
        lo, hi = A0.quantile(0.02, 0), A0.quantile(0.98, 0); rangev = (A0.quantile(0.99, 0) - A0.quantile(0.01, 0)).clamp_min(1e-6)
        N = min(96, P0.shape[0]); ix = torch.arange(N); h0, h1, h2, a_real, a_real2 = P0[:N], P1[:N], P2[:N], A0[:N], A1[:N]
        pool_states = torch.cat([P0[N:], P1[N:]]); real_move = (P1 - P0); med_move = float(real_move.norm(dim=1).median())
        sp_state = float(nn_dist(pool_states[:1024], pool_states, skip_self=True).median()); sp_code = float(nn_dist(A0[N:N + 1024], A0[N:], skip_self=True).median())
        K = 64; nbr = torch.cdist(h0, P0[N:]).topk(K, largest=False).indices + N                                          # the K real states nearest to each test state
        def local_move_gap(pred):                                                                                           # distance from the imagined move to the nearest REAL move made from a nearby state,
            mv = pred - h0; out_ = []                                                                                       # in units of the same distance for the real move of that state
            for s in range(N):
                R = real_move[nbr[s]]; out_.append(float(torch.cdist(mv[s][None], R).min()))
            ref = [float(torch.cdist(real_move[s][None], real_move[nbr[s]]).min()) for s in range(N)]
            return np.array(out_), np.array(ref)
        kinds = {}
        with torch.no_grad():
            perm = torch.randperm(P0.shape[0] - N, generator=g)[:N] + N
            kinds["real action of this state"] = a_real
            kinds["real action of another state"] = A0[perm]
            kinds["midway between two real actions"] = 0.5 * (A0[perm] + A0[torch.randperm(P0.shape[0] - N, generator=g)[:N] + N])
            kinds["anywhere in the planner's box"] = lo + (hi - lo) * torch.rand(N, A0.shape[1], generator=g)
        # the action a one-step search prefers for reaching the true next state (planner settings: AdamW, lr 0.1, 90 steps, box clip, best of 16 starts)
        S_ = 16; a = (lo + (hi - lo) * torch.rand(N, S_, A0.shape[1], generator=g)).requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.1)
        base1 = ((h0 - h1) ** 2).sum(-1).clamp_min(1e-12)
        for _ in range(90):
            c = ((step(h0[:, None].expand(-1, S_, -1).reshape(-1, h0.shape[-1]), a.reshape(-1, A0.shape[1])).view(N, S_, -1) - h1[:, None]) ** 2).sum(-1) / base1[:, None]
            opt.zero_grad(); c.sum().backward(); opt.step()
            with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
        with torch.no_grad():
            c = ((step(h0[:, None].expand(-1, S_, -1).reshape(-1, h0.shape[-1]), a.reshape(-1, A0.shape[1])).view(N, S_, -1) - h1[:, None]) ** 2).sum(-1) / base1[:, None]
            a_s = a.detach()[ix, c.argmin(1)]; kinds["chosen by the search"] = a_s; c_search = c.min(1).values; c_real = ((step(h0, a_real) - h1) ** 2).sum(-1) / base1
        r = {"n": int(N), "median_real_move": med_move, "state_spacing": sp_state, "code_spacing": sp_code, "A": {}}
        with torch.no_grad():
            for name, acts in kinds.items():
                pr = step(h0, acts); gap, ref = local_move_gap(pr)
                r["A"][name] = {"move_size_rel": float(((pr - h0).norm(dim=1) / med_move).median()),
                                "state_offmanifold": float((nn_dist(pr, pool_states) / sp_state).median()),
                                "move_unlike_real_moves_nearby": float(np.median(gap / np.maximum(ref, 1e-9))),
                                "share_moves_unlike_any_nearby": float(np.mean(gap > np.quantile(ref, 0.95))),
                                "code_dist_to_real": float((nn_dist(acts, A0[N:]) / sp_code).median()),
                                "miss_of_true_next": float((((pr - h1) ** 2).sum(-1) / base1).median())}
            r["A"]["true next state (reference)"] = {"state_offmanifold": float((nn_dist(h1, pool_states) / sp_state).median())}
            r["search"] = {"imagined_cost_search": float(c_search.median()), "imagined_cost_real_action": float(c_real.median()), "share_search_below_real": float((c_search < c_real).float().mean()),
                           "code_dist_search_to_real_action_over_range": float(((a_s - a_real) / rangev).norm(dim=1).median())}
        # B: per-dimension effect, model against data.  Data: ridge fit of the real move on the standardised code (global linear effect of each dimension)
        with torch.no_grad():
            Z = (A0 - A0.mean(0)) / A0.std(0).clamp_min(1e-6); Y = real_move - real_move.mean(0); Bd = torch.linalg.solve(Z.T @ Z + 1e-3 * len(Z) * torch.eye(Z.shape[1]), Z.T @ Y)   # (L, D): move per sd of dimension d, in the data
        Jm = []
        for s in range(min(48, N)):
            Jm.append(torch.autograd.functional.jacobian(lambda x: step(h0[s][None], x[None])[0], a_real[s]) * A0.std(0).clamp_min(1e-6)[None])                    # (D, L): move per sd of dimension d, in the model
        Jm = torch.stack(Jm); Jbar = Jm.mean(0).T                                                                                                                # (L, D)
        cs = torch.nn.functional.cosine_similarity(Jbar, Bd, dim=1); r["B"] = {"cos_model_vs_data_per_dim": [float(x) for x in cs], "size_model_over_data_per_dim": [float(x) for x in (Jbar.norm(dim=1) / Bd.norm(dim=1).clamp_min(1e-9))],
            "overlap_data": float((lambda s_: s_[0] / s_[-1].clamp_min(1e-9))(torch.linalg.svdvals(Bd))), "overlap_model_mean_effect": float((lambda s_: s_[0] / s_[-1].clamp_min(1e-9))(torch.linalg.svdvals(Jbar))),
            "linear_r2_of_real_move_on_code": float(1 - ((Y - Z @ Bd) ** 2).sum() / (Y ** 2).sum())}
        # C: a 2-step plan towards the true state two segments ahead; the real path passes through h1
        S2 = 16; a = (lo + (hi - lo) * torch.rand(N, S2, 2, A0.shape[1], generator=g)).requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.1); base2 = ((h0 - h2) ** 2).sum(-1).clamp_min(1e-12)
        def roll(a_):
            mid = step(h0[:, None].expand(-1, S2, -1).reshape(-1, h0.shape[-1]), a_[:, :, 0].reshape(-1, A0.shape[1])); fin = step(mid, a_[:, :, 1].reshape(-1, A0.shape[1])); return mid.view(N, S2, -1), fin.view(N, S2, -1)
        for _ in range(90):
            mid, fin = roll(a); c = ((fin - h2[:, None]) ** 2).sum(-1) / base2[:, None]; opt.zero_grad(); c.sum().backward(); opt.step()
            with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
        with torch.no_grad():
            mid, fin = roll(a); c = ((fin - h2[:, None]) ** 2).sum(-1) / base2[:, None]; b = c.argmin(1); midb = mid[ix, b]; mid_real = step(h0, a_real); fin_real = step(mid_real, a_real2)
            r["C"] = {"imagined_cost_plan": float(c.min(1).values.median()), "imagined_cost_real_actions": float((((fin_real - h2) ** 2).sum(-1) / base2).median()),
                      "share_plan_below_real_actions": float((c.min(1).values < ((fin_real - h2) ** 2).sum(-1) / base2).float().mean()),
                      "waypoint_to_true_midpoint_rel": float((((midb - h1) ** 2).sum(-1) / base1).median()), "waypoint_real_actions_to_true_midpoint_rel": float((((mid_real - h1) ** 2).sum(-1) / base1).median()),
                      "waypoint_offmanifold": float((nn_dist(midb, pool_states) / sp_state).median()), "waypoint_real_actions_offmanifold": float((nn_dist(mid_real, pool_states) / sp_state).median()),
                      "plan_code_dist_to_real": float((nn_dist(a.detach()[ix, b].reshape(-1, A0.shape[1]), A0[N:]) / sp_code).median())}
        rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1); print(f"{env}/{arm}", json.dumps(r)[:600], flush=True)
    except Exception as e:
        import traceback; print("ERR", arm, repr(e)[:300], flush=True); traceback.print_exc()
print("saved")
