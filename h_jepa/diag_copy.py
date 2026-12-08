"""Is copying the state a strong baseline? CPU diagnostic (Nov 25).  usage: diag_copy.py ENV HELD ARM [ARM ...]
For true segments of HELD lower steps on the validation cache, in the arm's own level-2 embedding:
  copy        ||h_next - h||^2                       (predict no change)
  model       ||step(h, a*) - h_next||^2             (the arm's one-step prediction, with the factored combine when present)
  static      share of the embedding's variance over the data that is NOT change: 1 - E||h_next - h||^2 / (2 Var(h))
  cost_floor  the share of the planner's one-step goal cost that does not depend on the action: over 64 on-distribution latents per
              state, min_a cost / mean_a cost with cost(a) = ||step(h, a) - h_next||^2
Merges into results/diag/copy.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; held = int(sys.argv[2]); arms = sys.argv[3:]; torch.manual_seed(0)
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt', 'droid': 'droid_l1_val.pt'}[env] }", "cpu")
tab = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {held: 1.0}, 123); out = f"{H}/results/diag/copy.json"
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    span = 3 * held + 2; starts, _ = table_items(tab, vc, span); pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(3000, starts.numel()), replace=False)); emb, act = vc.span(starts[pick], span)
    with torch.no_grad():
        h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 3), held, dtype=torch.long), d_max); h0, hg, c0, a = h[:, 0].float(), h[:, 1].float(), c[:, 0].float(), lat[:, 0].float()
        def step(hh, cc, aa):
            e = torch.cat([j.predict(hh[i:i + 1024, None], cc[i:i + 1024, None])[:, 0] for i in range(0, len(hh), 1024)])
            return e if not fact else j.factored_combine(hh[:, None], aa[:, None], torch.full((hh.shape[0], 1), float(held)), e[:, None])[:, 0]
        pred = step(h0, c0, a); copy = ((hg - h0) ** 2).sum(-1); model = ((pred - hg) ** 2).sum(-1); var = float(((h0 - h0.mean(0)) ** 2).sum(-1).mean())
        r = {"env": env, "held": held, "factored": fact, "n": int(len(h0)), "copy": float(copy.mean()), "model": float(model.mean()), "model_over_copy": float(model.mean() / copy.mean()), "copy_over_var": float(copy.mean() / (2 * var)), "static_share": float(1 - copy.mean() / (2 * var))}
        S, A = min(128, len(h0)), 64; floors = []
        for s in range(S):
            idx = torch.randint(0, len(a), (A,)); cost = ((step(h0[s][None].expand(A, -1), c0[idx], a[idx]) - hg[s]) ** 2).sum(-1); floors.append(float(cost.min() / cost.mean()))
        r["cost_floor_share"] = float(np.mean(floors))
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1); print(f"{env}/{arm}", json.dumps(r), flush=True)
print("saved")
