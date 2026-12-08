"""Planner-side landscape diagnostic (Nov 5).  usage: diag_landscape.py ENV ARM [ARM ...]
The planner searches over the level-2 macro-action latent (4-d) and scores candidates by the predictor's distance to the goal.
For true length-2 segments on the validation cache (start state h0, goal = level-2 state at the true end, true latent a*):
  cost(a) = ||predict(h0, c(a, d=2)) - h_goal||^2 / ||h0 - h_goal||^2  on a grid over the latent (per-dim 1st..99th percentile of the arm's own latents).
Per segment: best grid cost; cost at a*; local minima count; basin share of the global minimum under greedy axis descent;
normalised latent distance from the grid argmin to a*; roughness (mean |neighbour cost difference| / cost range).  Merges into results/diag/landscape.json."""
import json, os, sys, numpy as np, torch, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; dev = "cuda" if torch.cuda.is_available() else "cpu"; env = sys.argv[1]; arms = sys.argv[2:]; G = int(os.environ.get("LS_GRID", 11)); N = int(os.environ.get("LS_N", 256))
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", dev); n_steps = {e: vc.T2[e] for e in vc.eps}
uni = BoundaryTable.random_lengths(n_steps, {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, 123)
out = f"{H}/results/diag/{os.environ.get('LS_OUT', 'landscape.json')}"; rep = json.load(open(out)) if os.path.exists(out) else {}
def neighbours(shape):
    idx = np.arange(np.prod(shape)).reshape(shape); nb = []
    for ax in range(len(shape)):
        for s in (-1, 1):
            r = np.roll(idx, -s, axis=ax); sl = [slice(None)] * len(shape); sl[ax] = slice(0, 1) if s == 1 else slice(-1, None); edge = np.ones(shape, bool); edge[tuple(sl)] = False  # drop wrap-around at the edge
            nb.append((r.reshape(-1), edge.reshape(-1)))
    return nb
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2)
    if not hasattr(j, "seg_d_max"): print("skip (level 2 not segmented)", arm, flush=True); continue
    d_max = int(j.seg_d_max)
    starts, lens = table_items(uni, vc, 10); keep = lens[:, 0] == 2; starts = starts[keep]
    with torch.no_grad():
        LAT = []
        for i in range(0, starts.numel(), 2048):
            emb, act = vc.span(starts[i:i + 2048], 10); _, _, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 1), 2, device=dev, dtype=torch.long), d_max); LAT.append(lat[:, 0].float())
        LAT = torch.cat(LAT); lo, hi = LAT.quantile(0.01, 0), LAT.quantile(0.99, 0); D = LAT.shape[1]
        axes = [torch.linspace(float(lo[k]), float(hi[k]), G, device=dev) for k in range(D)]; grid = torch.cartesian_prod(*axes)        # (G^D, D)
        shape = (G,) * D; nb = neighbours(shape); rng = np.random.default_rng(0); pick = torch.as_tensor(rng.choice(starts.numel(), min(N, starts.numel()), replace=False), device=dev)
        emb, act = vc.span(starts[pick], 10); h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 1), 2, device=dev, dtype=torch.long), d_max)
        h0, hg, a_star = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float(); base = ((h0 - hg) ** 2).sum(-1)
        dur = j.dur_embed(torch.full((1, 1, 1), 2 / d_max, device=dev)).float()
        cg = (j.action_embed(grid[:, None]).float() + dur)                                               # (G^D, 1, D2)
        res = {"best": [], "true": [], "n_min": [], "basin": [], "argmin_dist": [], "rough": [], "rank_true": []}
        rangev = (hi - lo).clamp_min(1e-6)
        for s in range(h0.shape[0]):
            pred = torch.cat([j.predict(h0[s][None, None].expand(len(cg[i:i + 4096]), 1, -1), cg[i:i + 4096]) for i in range(0, len(cg), 4096)])[:, 0]
            cost = ((pred - hg[s]) ** 2).sum(-1) / base[s]
            ct = ((j.predict(h0[s][None, None], (j.action_embed(a_star[s][None, None]).float() + dur)) [0, 0] - hg[s]) ** 2).sum() / base[s]
            cn = cost.cpu().numpy(); best = int(cn.argmin()); res["best"].append(float(cn[best])); res["true"].append(float(ct)); res["rank_true"].append(float((cn < float(ct)).mean()))
            is_min = np.ones(len(cn), bool); down = np.full(len(cn), -1); bestnb = cn.copy()
            for r_idx, edge in nb:
                nbc = np.where(edge, cn[r_idx], np.inf); is_min &= ~(nbc < cn); better = nbc < bestnb; down[better] = r_idx[better]; bestnb = np.minimum(bestnb, nbc)
            res["n_min"].append(int(is_min.sum()))
            cur = np.arange(len(cn))
            for _ in range(G * D): nxt = np.where(down[cur] >= 0, down[cur], cur); cur = nxt
            res["basin"].append(float((cur == best).mean()))
            res["argmin_dist"].append(float(((grid[best] - a_star[s]) / rangev).norm()))
            diffs = [np.abs(cn[r_idx] - cn)[edge] for r_idx, edge in nb]; res["rough"].append(float(np.concatenate(diffs).mean() / (cn.max() - cn.min() + 1e-8)))
        summ = {k: {"mean": float(np.mean(v)), "median": float(np.median(v))} for k, v in res.items()}; summ.update(env=env, grid=G, dims=D, n=len(res["best"]), lat_range=[float(x) for x in rangev], per_segment={k: [float(x) for x in v] for k, v in res.items()}, segment_starts=[int(x) for x in starts[pick].cpu()])
        rep[f"{env}/{arm}"] = summ; print(f"{env}/{arm}", json.dumps(summ), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print("saved")
