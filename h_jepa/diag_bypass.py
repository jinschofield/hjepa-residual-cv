"""Why does the bypass plan better? CPU diagnostic (Nov 25).  usage: diag_bypass.py ENV ARM [ARM ...]
For true length-2 segments of the validation cache (start state h0, goal hg = the level-2 state at the true end, true macro-action
latent a*), with the model's full one-step map  step(h, a) = predict(h, c(a))  for a plain arm and  h + Delta(a) + predict(h, c(a))
for a factored arm, this measures, per arm:
  fit        one-step error of step(h0, a*) against hg, relative to ||h0 - hg||^2
  parts      (factored only) share of the predicted change carried by Delta, and cos(Delta, eps)
  additivity over a grid of latents x a set of states, the share of the variance of the predicted change step(h, a) - h that a
             state-free function of a explains (two-way ANOVA main effect of a), and the share a linear function of a explains
  jacobian   singular values of d step / d a at a*, their condition number, and how well the action subspace at one state
             matches the subspace at another (mean principal cosine)
  landscape  cost(a) = ||step(h0, a) - hg||^2 / ||h0 - hg||^2 on the grid: best cost, cost at a*, rank of a*, number of local
             minima, basin share of the global minimum, distance from the argmin to a*
  descent    Adam from random starts in the latent range (the planner's situation): final cost, share of starts ending within
             10% of the grid optimum, steps to get within 2x of it; and the same for a two-segment chain towards the state two
             segments ahead
Merges into results/diag/bypass.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; dev = "cpu"; env = sys.argv[1]; arms = sys.argv[2:]
G = int(os.environ.get("BP_GRID", 9)); N = int(os.environ.get("BP_N", 96)); torch.manual_seed(0)
vc = Cache(os.environ.get("BP_CACHE") or f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", dev); n_steps = {e: vc.T2[e] for e in vc.eps}
tab = BoundaryTable.random_lengths(n_steps, {2: 1.0}, 123)
out = f"{H}/results/diag/{os.environ.get('BP_OUT', 'bypass.json')}"

def neighbours(shape):
    idx = np.arange(np.prod(shape)).reshape(shape); nb = []
    for ax in range(len(shape)):
        for s in (-1, 1):
            r = np.roll(idx, -s, axis=ax); sl = [slice(None)] * len(shape); sl[ax] = slice(0, 1) if s == 1 else slice(-1, None); edge = np.ones(shape, bool); edge[tuple(sl)] = False
            nb.append((r.reshape(-1), edge.reshape(-1)))
    return nb

for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    for p in m.parameters(): p.requires_grad_(False)
    dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
    def step(h, a):                                                       # h (B, D), a (B, L) -> (B, D)
        eps = j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur_emb)[:, 0]
        if not fact: return eps
        return j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), eps[:, None])[:, 0]
    starts, lens = table_items(tab, vc, 3 * 2 + 2); rng = np.random.default_rng(0); pick = torch.as_tensor(rng.choice(starts.numel(), min(N, starts.numel()), replace=False))
    emb, act = vc.span(starts[pick], 3 * 2 + 2)
    with torch.no_grad():
        h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 3), 2, dtype=torch.long), d_max)
        h0, hg, hg2, a_star, a_star2 = h[:, 0].float(), h[:, 1].float(), h[:, 2].float(), lat[:, 0].float(), lat[:, 1].float(); base = ((h0 - hg) ** 2).sum(-1); base2 = ((h0 - hg2) ** 2).sum(-1)
        # latent range from a larger sample
        big = torch.as_tensor(rng.choice(starts.numel(), min(4096, starts.numel()), replace=False)); e2, a2 = vc.span(starts[big], 3 * 2 + 2)
        _, _, LAT = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], 3), 2, dtype=torch.long), d_max); LAT = LAT[:, 0].float()
        lo, hi = LAT.quantile(0.01, 0), LAT.quantile(0.99, 0); D = LAT.shape[1]; rangev = (hi - lo).clamp_min(1e-6)
        grid = torch.cartesian_prod(*[torch.linspace(float(lo[k]), float(hi[k]), G) for k in range(D)]); shape = (G,) * D; nb = neighbours(shape)
        r = {"env": env, "factored": fact, "n": int(h0.shape[0]), "latent_dim": int(D), "params_level2": int(sum(p.numel() for p in j.parameters()))}
        pred_true = step(h0, a_star); r["fit_rel"] = float((((pred_true - hg) ** 2).sum(-1) / base).mean())
        if fact:
            dl = j.action_effect(a_star[:, None], torch.full((h0.shape[0], 1), 2.0))[:, 0]; ep = pred_true - h0 - dl
            r["delta_share"] = float((dl.norm(dim=-1) ** 2 / ((dl.norm(dim=-1) ** 2) + (ep.norm(dim=-1) ** 2))).mean()); r["cos_delta_eps"] = float(torch.nn.functional.cosine_similarity(dl, ep, dim=-1).mean())
            r["delta_explains_true_change"] = float(1 - (((hg - h0 - dl) ** 2).sum(-1) / base).mean())
        # additivity: predicted change on (states x latents); here the data latents of other segments, so the latents are on-distribution
        S = min(48, h0.shape[0]); A = min(96, LAT.shape[0]); lat_set = LAT[:A]
        CH = torch.stack([step(h0[s][None].expand(A, -1), lat_set) - h0[s] for s in range(S)])                 # (S, A, D)
        gm = CH.mean((0, 1), keepdim=True); a_main = CH.mean(0, keepdim=True) - gm; s_main = CH.mean(1, keepdim=True) - gm; tot = ((CH - gm) ** 2).sum()
        r["var_share_action_only"] = float((a_main ** 2).sum() * S / tot); r["var_share_state_only"] = float((s_main ** 2).sum() * A / tot); r["var_share_interaction"] = float(1 - r["var_share_action_only"] - r["var_share_state_only"])
        X = torch.cat([lat_set, torch.ones(A, 1)], 1); lin = []
        for s in range(S):
            Y = CH[s]; W = torch.linalg.lstsq(X, Y).solution; res_ = ((Y - X @ W) ** 2).sum(); lin.append(float(1 - res_ / ((Y - Y.mean(0)) ** 2).sum()))
        r["linear_in_action_r2"] = float(np.mean(lin))
        # the same additivity for the TRUE change in the data: how state-free is the real effect of a macro-action? (reference, same for every arm up to the encoder)
    # jacobian at a*
    sv, bases = [], []
    for s in range(min(48, h0.shape[0])):
        J = torch.autograd.functional.jacobian(lambda a: step(h0[s][None], a[None])[0], a_star[s])              # (Dstate, L)
        U, Sv, _ = torch.linalg.svd(J * rangev[None], full_matrices=False); sv.append(Sv.numpy()); bases.append(U)
    sv = np.array(sv); r["jac_sv_mean"] = [float(x) for x in sv.mean(0)]; r["jac_cond"] = float(np.median(sv[:, 0] / np.maximum(sv[:, -1], 1e-9)))
    pc = [float(torch.linalg.svdvals(bases[a].T @ bases[b]).mean()) for a in range(0, len(bases), 3) for b in range(a + 1, len(bases), 3)]; r["jac_subspace_agreement"] = float(np.mean(pc))
    # landscape on the grid
    res = {k: [] for k in ("best", "true", "rank_true", "n_min", "basin", "argmin_dist")}; best_cost = []
    with torch.no_grad():
        for s in range(h0.shape[0]):
            pred = torch.cat([step(h0[s][None].expand(len(grid[i:i + 4096]), -1), grid[i:i + 4096]) for i in range(0, len(grid), 4096)])
            cn = (((pred - hg[s]) ** 2).sum(-1) / base[s]).numpy(); ct = float((((pred_true[s] - hg[s]) ** 2).sum() / base[s])); b = int(cn.argmin())
            res["best"].append(float(cn[b])); res["true"].append(ct); res["rank_true"].append(float((cn < ct).mean())); best_cost.append(float(cn[b]))
            is_min = np.ones(len(cn), bool); down = np.full(len(cn), -1); bestnb = cn.copy()
            for r_idx, edge in nb:
                nbc = np.where(edge, cn[r_idx], np.inf); is_min &= ~(nbc < cn); better = nbc < bestnb; down[better] = r_idx[better]; bestnb = np.minimum(bestnb, nbc)
            res["n_min"].append(int(is_min.sum())); cur = np.arange(len(cn))
            for _ in range(G * D): cur = np.where(down[cur] >= 0, down[cur], cur)
            res["basin"].append(float((cur == b).mean())); res["argmin_dist"].append(float(((grid[b] - a_star[s]) / rangev).norm()))
    r["landscape"] = {k: {"mean": float(np.mean(v)), "median": float(np.median(v))} for k, v in res.items()}
    # descent from random starts: one segment, and a chain of two
    K = 16; T = 60; bc = torch.as_tensor(best_cost)
    def descend(nseg, goal, basev):
        a = (lo + (hi - lo) * torch.rand(h0.shape[0], K, nseg, D)).requires_grad_(True); opt = torch.optim.Adam([a], lr=0.05 * float(rangev.mean())); hist = []
        for t in range(T):
            hcur = h0[:, None].expand(-1, K, -1).reshape(-1, h0.shape[-1])
            for q in range(nseg): hcur = step(hcur, a[:, :, q].reshape(-1, D))
            cost = ((hcur.view(h0.shape[0], K, -1) - goal[:, None]) ** 2).sum(-1) / basev[:, None]; opt.zero_grad(); cost.sum().backward(); opt.step()
            with torch.no_grad(): a.copy_(torch.max(torch.min(a, hi + 0.5 * rangev), lo - 0.5 * rangev))
            hist.append(cost.detach())
        return torch.stack(hist), a.detach()                                                               # (T, B, K)
    h1, a1 = descend(1, hg, base); fin = h1[-1]
    r["descent1"] = {"final_mean": float(fin.mean()), "final_median": float(fin.median()), "best_of_starts_mean": float(fin.min(1).values.mean()), "share_within_10pct_of_grid_best": float((fin <= bc[:, None] * 1.1 + 0.01).float().mean()),
                     "spread_over_starts": float(fin.std(1).mean()), "cost_at_step": {str(t): float(h1[t].mean()) for t in (0, 5, 10, 20, 40, 59)}, "dist_to_true_latent": float(((a1[:, :, 0] - a_star[:, None]) / rangev).norm(dim=-1).mean())}
    h2, a2_ = descend(2, hg2, base2); fin2 = h2[-1]
    with torch.no_grad():
        mid = step(h0[:, None].expand(-1, K, -1).reshape(-1, h0.shape[-1]), a2_[:, :, 0].reshape(-1, D)).view(h0.shape[0], K, -1)
        true2 = (((step(step(h0, a_star), a_star2) - hg2) ** 2).sum(-1) / base2)
    r["descent2"] = {"final_mean": float(fin2.mean()), "final_median": float(fin2.median()), "best_of_starts_mean": float(fin2.min(1).values.mean()), "spread_over_starts": float(fin2.std(1).mean()),
                     "cost_true_latents": float(true2.mean()), "share_below_true_latents": float((fin2 < true2[:, None]).float().mean()),
                     "midpoint_dist_to_true_mid_rel": float((((mid - hg[:, None]) ** 2).sum(-1) / base[:, None]).mean()), "cost_at_step": {str(t): float(h2[t].mean()) for t in (0, 5, 10, 20, 40, 59)}}
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1)
    print(f"{env}/{arm}", json.dumps(r), flush=True)
print("saved")
