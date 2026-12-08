"""Are the planner's imagined waypoints anchored to the current state? CPU diagnostic (Nov 25).  usage: diag_anchor.py ENV HELD ARM [...]
Per arm, for validation states h and macro-action latents a: predicted displacement ||step(h, a) - h|| relative to the median true
displacement, for (i) on-distribution latents (other segments' true latents) and (ii) off-distribution latents (the latent scaled about
its mean by 2x and 4x, where a gradient planner can wander); and the cosine between the predicted change and the true change at a*.
Merges into results/diag/anchor.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; held = int(sys.argv[2]); arms = sys.argv[3:]; torch.manual_seed(0)
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt', 'droid': 'droid_l1_val.pt', 'humanoid': 'humanoid_l1_val.pt', 'scene': 'scene_l1_val.pt'}.get(env, env + '_l1_val.pt') }", "cpu")
tab = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {held: 1.0}, 123); out = f"{H}/results/diag/anchor_k_{env}.json"
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    span = 3 * held + 2; starts, _ = table_items(tab, vc, span); pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(2000, starts.numel()), replace=False)); emb, act = vc.span(starts[pick], span)
    with torch.no_grad():
        h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 3), held, dtype=torch.long), d_max); h0, hg, a = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float()
        dur = j.dur_embed(torch.full((1, 1, 1), held / d_max)).float(); mu = a.mean(0)
        def step(hh, aa):
            e = j.predict(hh[:, None], j.action_embed(aa[:, None]).float() + dur)[:, 0]
            return e if not fact else j.factored_combine(hh[:, None], aa[:, None], torch.full((hh.shape[0], 1), float(held)), e[:, None])[:, 0]
        true = (hg - h0).norm(dim=-1); med = float(true.median()); S, A = 128, 64; r = {"env": env, "factored": fact, "median_true_disp": med}
        sd = a.std(0); lo, hi = a.quantile(0.02, 0), a.quantile(0.98, 0); r["real_dist_to_mean_over_std"] = float(((a - mu).norm(dim=1) / sd.norm()).mean()); r["real_sat_frac"] = float((((a - (lo + hi) / 2) / ((hi - lo) / 2)).abs() > 0.95).float().mean())
        def probe(name, make):
            d = []
            for s in range(S):
                idx = torch.randint(0, len(a), (A,)); d.append((step(h0[s][None].expand(A, -1), make(a[idx])) - h0[s]).norm(dim=-1) / med)
            d = torch.stack(d); r[f"disp_{name}_median"] = float(d.median()); r[f"disp_{name}_p95"] = float(d.quantile(0.95))
        for k in (1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0): probe(f"k{k:g}", lambda x, k=k: mu + k * (x - mu))
        probe("box", lambda x: lo + (hi - lo) * torch.rand_like(x))
        def sat(x, p):
            m_ = torch.rand_like(x) < p; edge = torch.where(torch.rand_like(x) < 0.5, lo.expand_as(x), hi.expand_as(x)); return torch.where(m_, edge, x)
        for p_ in (0.25, 0.5, 0.75): probe(f"sat{p_:g}", lambda x, p_=p_: sat(x, p_))
        pc = step(h0[:512], a[:512]) - h0[:512]; r["cos_pred_true_change"] = float(torch.nn.functional.cosine_similarity(pc, (hg - h0)[:512], dim=-1).mean()); r["pred_over_true_norm"] = float((pc.norm(dim=-1) / true[:512]).median())
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1); print(f"{env}/{arm}", json.dumps(r), flush=True)
print("saved")
