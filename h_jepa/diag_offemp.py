"""Do unfamiliar actions lead to DIFFERENT imagined futures?  CPU diagnostic (Nov 26).  usage: diag_offemp.py ENV HELD ARM [ARM ...]
The informed half restated: outside the trained range the imagined outcome should not depend on the action (it need not be "no move").
For validation states h (segments of HELD lower steps) and K=16 actions per state, drawn four ways:
  real      other segments' real macro-action latents                              (inside the trained range)
  shuffle   each latent dimension taken from a different real action               (ordinary in size, between real actions: what the planner picks)
  x2, x4    real latents scaled to 2x / 4x their distance from the mean action
two numbers per kind:
  spread    mean over states of the RMS distance of the K imagined next states from their per-state mean, over the median real move
            (how different the futures are across actions; 0 = the action does not matter)
  emp       E = -1/2 sum_d ln(1 - R_d^2) in nats: held-out ridge read-out of the action (standardised within its kind) from (h, imagined next state)
  move      median imagined move over the median real move (the old measure, for reference)
Writes results/diag/offemp_<ENV>.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; held = int(sys.argv[2]); arms = sys.argv[3:]; torch.manual_seed(0)
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_train.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", "cpu")
tab = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {held: 1.0}, 123); out = f"{H}/results/diag/offemp_{env}.json"
def ridge_emp(X, Y):
    n = len(X); tr = slice(0, n // 2); te = slice(n // 2, n); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Xs = (X - mu) / sd; Xs = torch.cat([Xs, torch.ones(n, 1)], 1)
    A = Xs[tr].T @ Xs[tr] + 1e-2 * len(Xs[tr]) * torch.eye(Xs.shape[1]); W = torch.linalg.solve(A, Xs[tr].T @ Y[tr]); e = Xs[te] @ W - Y[te]
    r2 = (1 - (e ** 2).mean(0) / Y[te].var(0).clamp_min(1e-10)).clamp(0, 0.999); return float(-0.5 * torch.log1p(-r2).sum())
rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    j = torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False)); span = 3 * held + 2
    starts, _ = table_items(tab, vc, span); pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(3000, starts.numel()), replace=False)); emb, act = vc.span(starts[pick], span)
    with torch.no_grad():
        h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 3), held, dtype=torch.long), d_max); h0, hg, a = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float()
        def step(hh, aa):
            L = torch.full((hh.shape[0], 1), float(held)); cc = j.action_embed(aa[:, None]) + j.dur_embed((L / d_max)[..., None])
            e = torch.cat([j.predict(hh[i:i + 2048, None], cc[i:i + 2048])[:, 0] for i in range(0, len(hh), 2048)])
            return e if not fact else j.factored_combine(hh[:, None], aa[:, None], L, e[:, None])[:, 0]
        N, K = len(h0), 16; S = min(600, N); med = float((hg - h0).norm(dim=-1).median()); mu = a.mean(0); g = torch.Generator().manual_seed(0)
        idx = torch.randint(0, N, (S, K), generator=g); real = a[idx]                                              # (S, K, A) other segments' real actions
        shuf = torch.stack([a[torch.randint(0, N, (S, K), generator=g), d] for d in range(a.shape[-1])], -1)       # each dimension from a different real action
        kinds = {"real": real, "shuffle": shuf, "x2": mu + 2 * (real - mu), "x4": mu + 4 * (real - mu)}; r = {"env": env, "factored": fact, "median_true_move": med, "n_states": S, "k": K}
        for name, acts in kinds.items():
            hh = h0[:S, None].expand(S, K, -1).reshape(S * K, -1); aa = acts.reshape(S * K, -1); p = step(hh, aa); P = p.view(S, K, -1)
            spread = float(((P - P.mean(1, keepdim=True)) ** 2).sum(-1).mean(1).sqrt().mean()) / med; move = float((p - hh).norm(dim=-1).median()) / med
            perm = torch.randperm(S * K, generator=g); Y = (aa - aa.mean(0)) / (aa.std(0) + 1e-6); emp = ridge_emp(torch.cat([hh, p], 1)[perm], Y[perm])
            r[name] = {"spread": spread, "emp": emp, "move": move}
    rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1)
    print(f"{env}/{arm}", " | ".join(f"{k}: spread {v['spread']:.2f} emp {v['emp']:.2f} move {v['move']:.2f}" for k, v in r.items() if isinstance(v, dict)), flush=True)
print("saved")
