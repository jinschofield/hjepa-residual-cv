"""Can the model tell, at test time and from itself alone, where it is imagining?  CPU diagnostic (Nov 25).
usage: diag_offchart.py ENV HELD ARM [ARM ...]
Detector: an inverse model g(h, f(h, a)) -> a fitted on the arm's own imagined transitions for training-like (state, action) pairs.
Its per-sample recovery error needs no ground truth, so a planner could use it as a cost.  Checked four ways on held-out segments:
  wrong     on REAL pairs, rank correlation between the recovery error and the model's true prediction error (does it flag mistakes?)
  mismatch  AUROC, real pairs vs familiar states paired with another segment's familiar action
  act_x2/4  AUROC, real pairs vs actions scaled to 2x / 4x their spread about the mean
  state_x2  AUROC, real pairs vs states scaled to 2x their spread about the mean (unfamiliar state, familiar action)
Also the same AUROCs for a ground-truth-free baseline, the size of the imagined move ||f(h,a) - h||.
Writes results/diag/offchart_<ENV>.json (one file per environment: no concurrent merges)."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; held = int(sys.argv[2]); arms = sys.argv[3:]; torch.manual_seed(0)
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt', 'droid': 'droid_l1_val.pt'}[env] }", "cpu")
tab = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {held: 1.0}, 123); out = f"{H}/results/diag/offchart_{env}.json"
def auroc(neg, pos):
    x = torch.cat([neg, pos]); r = torch.empty_like(x); r[x.argsort()] = torch.arange(len(x), dtype=x.dtype); return float((r[len(neg):].sum() - len(pos) * (len(pos) - 1) / 2) / (len(neg) * len(pos)))
def spearman(a, b):
    ra = a.argsort().argsort().float(); rb = b.argsort().argsort().float(); return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])
rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    span = 3 * held + 2; starts, _ = table_items(tab, vc, span); pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(4000, starts.numel()), replace=False)); emb, act = vc.span(starts[pick], span)
    with torch.no_grad():
        h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 3), held, dtype=torch.long), d_max); h0, hg, a = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float()
        def step(hh, aa):
            L = torch.full((hh.shape[0], 1), float(held)); cc = j.action_embed(aa[:, None]) + j.dur_embed((L / d_max)[..., None])
            e = torch.cat([j.predict(hh[i:i + 1024, None], cc[i:i + 1024])[:, 0] for i in range(0, len(hh), 1024)])
            return e if not fact else j.factored_combine(hh[:, None], aa[:, None], L, e[:, None])[:, 0]
        n = len(h0); ntr = int(0.7 * n); tr, te = slice(0, ntr), slice(ntr, n); p_real = step(h0, a)
        mu_h, sd_h = h0[tr].mean(0), h0[tr].std(0) + 1e-6; mu_a, sd_a = a[tr].mean(0), a[tr].std(0) + 1e-6
    feat = lambda hh, pp: torch.cat([(hh - mu_h) / sd_h, (pp - hh) / sd_h], -1)
    g = torch.nn.Sequential(torch.nn.Linear(2 * h0.shape[-1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, a.shape[-1])); opt = torch.optim.Adam(g.parameters(), 1e-3, weight_decay=1e-4)
    X, Y = feat(h0[tr], p_real[tr]), (a[tr] - mu_a) / sd_a
    for it in range(1500):
        idx = torch.randint(0, ntr, (256,)); loss = ((g(X[idx]) - Y[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        def score(hh, aa):
            pp = step(hh, aa); return ((g(feat(hh, pp)) - (aa - mu_a) / sd_a) ** 2).mean(-1), ((pp - hh) ** 2).sum(-1).sqrt()
        ht, at = h0[te], a[te]; perm = torch.randperm(len(at)); e_real, mv_real = score(ht, at); perr = ((p_real[te] - hg[te]) ** 2).sum(-1)
        r = {"env": env, "factored": fact, "n_test": int(len(ht)), "recovery_err_real": float(e_real.mean()), "wrong_spearman": spearman(e_real, perr), "wrong_spearman_move": spearman(mv_real, perr)}
        for k, (hh, aa) in {"mismatch": (ht, at[perm]), "act_x2": (ht, mu_a + 2 * (at - mu_a)), "act_x4": (ht, mu_a + 4 * (at - mu_a)), "state_x2": (mu_h + 2 * (ht - mu_h), at)}.items():
            e, mv = score(hh, aa); r[k + "_auroc"] = auroc(e_real, e); r[k + "_auroc_move"] = auroc(mv_real, mv); r[k + "_err"] = float(e.mean())
    rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1); print(f"{env}/{arm}", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
print("saved")
