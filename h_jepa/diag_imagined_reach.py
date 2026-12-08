"""Imagined reach (Nov 5).  usage: diag_imagined_reach.py ENV LEVEL ARM [ARM ...]
How far can the planner make the top level's predictor move in one held-length segment?  For N start states, the predictor is evaluated on a
9^D grid over the arm's own macro-action latent range (conditioned on the held length), and the displacement |predict(h0, a) - h0| is divided
by the median true displacement of a real held-length segment in the same latent.  Reports percentiles of that ratio over grid x starts.
LEVEL 2 reads the level-1 cache; LEVEL 3 reads the level-2 stream cache (authors' level 2).  Merges into results/diag/imagined_reach.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; dev = "cuda" if torch.cuda.is_available() else "cpu"; env, level = sys.argv[1], int(sys.argv[2]); arms = sys.argv[3:]
G = int(os.environ.get("IR_GRID", 9)); N = int(os.environ.get("IR_N", 128)); HELD = int(os.environ.get("IR_HELD", 2))
cache = {("ant", 2): "l1_val.pt", ("pusht", 2): "pusht_l1_val.pt", ("cube", 2): "cube_l1_val.pt", ("fourroom", 2): "fourroom_l1_val.pt", ("ant", 3): "ant_l3_val.pt", ("pusht", 3): "pusht_l3_val.pt"}[(env, level)]
cache = os.environ.get("IR_CACHE", cache)                                                   # Nov 10: override for the lifted level 3 (dense level-2 stream)
vc = Cache(f"{H}/l3cache/{cache}", dev); n_steps = {e: vc.T2[e] for e in vc.eps}
tab = BoundaryTable.random_lengths(n_steps, {HELD: 1.0}, 123); out = f"{H}/results/diag/imagined_reach.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(level)
    if not hasattr(j, "seg_d_max"): print("skip (not segmented)", arm); continue
    d_max = int(j.seg_d_max); starts, lens = table_items(tab, vc, 10); keep = lens[:, 0] == HELD; starts = starts[keep]
    with torch.no_grad():
        LAT, TRUE = [], []
        for i in range(0, starts.numel(), 2048):
            emb, act = vc.span(starts[i:i + 2048], 10); h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 1), HELD, device=dev, dtype=torch.long), d_max)
            LAT.append(lat[:, 0].float()); TRUE.append((h[:, 1] - h[:, 0]).norm(dim=-1).float())
        LAT, TRUE = torch.cat(LAT), torch.cat(TRUE); med_true = float(TRUE.median()); lo, hi = LAT.quantile(0.01, 0), LAT.quantile(0.99, 0); D = LAT.shape[1]
        grid = torch.cartesian_prod(*[torch.linspace(float(lo[k]), float(hi[k]), G, device=dev) for k in range(D)])
        rng = np.random.default_rng(0); pick = torch.as_tensor(rng.choice(starts.numel(), min(N, starts.numel()), replace=False), device=dev)
        emb, act = vc.span(starts[pick], 10); h, _, _ = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 1), HELD, device=dev, dtype=torch.long), d_max); h0 = h[:, 0].float()
        cg = j.action_embed(grid[:, None]).float() + j.dur_embed(torch.full((1, 1, 1), HELD / d_max, device=dev)).float()
        ratios = []
        for s_ in range(h0.shape[0]):
            pred = torch.cat([j.predict(h0[s_][None, None].expand(len(cg[i:i + 4096]), 1, -1), cg[i:i + 4096]) for i in range(0, len(cg), 4096)])[:, 0]
            ratios.append(((pred - h0[s_]).norm(dim=-1) / med_true).cpu())
        R = torch.cat(ratios).numpy()
    r = {"env": env, "level": level, "held": HELD, "median_true_disp": med_true, "n_starts": int(h0.shape[0]), "grid": G, "dims": D, "ratio_p50": float(np.percentile(R, 50)), "ratio_p90": float(np.percentile(R, 90)), "ratio_p99": float(np.percentile(R, 99)), "ratio_max": float(R.max()), "share_above_2x": float((R > 2).mean())}
    rep[f"{env}/L{level}/{arm}"] = r; print(f"{env}/L{level}/{arm}", json.dumps(r), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print("saved")
