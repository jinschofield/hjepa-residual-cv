"""Which test-time signal tells where a model is imagining?  CPU diagnostic (Nov 25).  usage: diag_offchart2.py ENV HELD BASE [BASE ...]
BASE is an arm name without the seed suffix; the three training seeds (BASE, BASE_ts43, BASE_ts44) are the ensemble.
Queries are defined on the RAW inputs, so they mean the same for every seed:
  real      held-out real (state, action) segments
  mismatch  a real state with another segment's real action sequence
  act_x2/4  raw actions scaled to 2x / 4x their spread about the mean
  state_x2  level-1 latents scaled to 2x their spread about the mean
Signals, all computable at planning time without ground truth (scored for the first seed's model):
  idm       recovery error of an inverse model g(h, f(h,a)) -> a fitted on that model's imagined transitions for training-like pairs
  disagree  spread of the three seeds' predicted change, each mapped to seed one's space by a linear map fitted on real training states
  density   mean distance to the 5 nearest training (state, action) pairs, standardised, state reduced to 32 principal components
  move      size of the imagined move
Reported: AUROC of each signal for real-vs-query, and on real pairs its rank correlation with the true prediction error ("wrong")."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; held = int(sys.argv[2]); bases = sys.argv[3:]; torch.manual_seed(0)
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt', 'droid': 'droid_l1_val.pt'}[env] }", "cpu")
tab = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {held: 1.0}, 123); out = f"{H}/results/diag/offchart2_{env}.json"
def auroc(neg, pos):
    x = torch.cat([neg, pos]).double(); r = torch.empty_like(x); r[x.argsort()] = torch.arange(len(x), dtype=x.dtype); return float((r[len(neg):].sum() - len(pos) * (len(pos) - 1) / 2) / (len(neg) * len(pos)))
def spearman(a, b):
    ra = a.argsort().argsort().float(); rb = b.argsort().argsort().float(); return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])
rep = json.load(open(out)) if os.path.exists(out) else {}
for base in bases:
    names = [base, base + "_ts43", base + "_ts44"]; cks = [f"{H}/ckpts/{env}/{n}/seed42/{n}_object.ckpt" for n in names]
    if not all(os.path.exists(c) for c in cks): print("skip", base, flush=True); continue
    js = [torch.load(c, map_location="cpu", weights_only=False).eval().get_level(2) for c in cks]
    span = 3 * held + 2; starts, _ = table_items(tab, vc, span); pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(4000, starts.numel()), replace=False)); emb, act = vc.span(starts[pick], span)
    emb, act = emb.float(), act.float(); n = emb.shape[0]; ntr = int(0.7 * n); L3 = lambda b: torch.full((b, 3), held, dtype=torch.long)
    def run(j, e, a_raw):
        with torch.no_grad():
            h, c, lat = segment_states_and_actions(j, e, a_raw, L3(e.shape[0]), int(j.seg_d_max)); h0, hg, a = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float(); Ln = torch.full((h0.shape[0], 1), float(held))
            cc = j.action_embed(a[:, None]) + j.dur_embed((Ln / int(j.seg_d_max))[..., None]); p = torch.cat([j.predict(h0[i:i + 1024, None], cc[i:i + 1024])[:, 0] for i in range(0, len(h0), 1024)])
            if bool(getattr(j, "factored", False)): p = j.factored_combine(h0[:, None], a[:, None], Ln, p[:, None])[:, 0]
        return h0, hg, a, p
    em, es = emb[:ntr].mean((0, 1)), emb[:ntr].std((0, 1)) + 1e-6; am, asd = act[:ntr].mean((0, 1)), act[:ntr].std((0, 1)) + 1e-6; perm = ntr + torch.randperm(n - ntr); te = torch.arange(ntr, n)
    Q = {"real": (emb[te], act[te]), "mismatch": (emb[te], act[perm]), "act_x2": (emb[te], am + 2 * (act[te] - am)), "act_x4": (emb[te], am + 4 * (act[te] - am)), "state_x2": (em + 2 * (emb[te] - em), act[te])}
    train = [run(j, emb[:ntr], act[:ntr]) for j in js]; h0, hg, a, p = train[0]
    mu_h, sd_h = h0.mean(0), h0.std(0) + 1e-6; mu_a, sd_a = a.mean(0), a.std(0) + 1e-6; feat = lambda hh, pp: torch.cat([(hh - mu_h) / sd_h, (pp - hh) / sd_h], -1)
    g = torch.nn.Sequential(torch.nn.Linear(2 * h0.shape[-1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, a.shape[-1])); opt = torch.optim.Adam(g.parameters(), 1e-3, weight_decay=1e-4); X, Y = feat(h0, p), (a - mu_a) / sd_a
    for it in range(1500):
        idx = torch.randint(0, ntr, (256,)); loss = ((g(X[idx]) - Y[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    one = lambda x: torch.cat([x, torch.ones(len(x), 1)], -1); maps = [None] + [torch.linalg.lstsq(one(t[0]), h0).solution for t in train[1:]]      # seed s space -> seed 1 space, fitted on real training states
    same = float((train[1][0] - h0).abs().max()) if train[1][0].shape == h0.shape else float("nan")
    U, S, V = torch.pca_lowrank((h0 - mu_h) / sd_h, q=min(32, h0.shape[-1])); key = lambda hh, aa: torch.cat([((hh - mu_h) / sd_h) @ V, (aa - mu_a) / sd_a], -1); K = key(h0, a)
    sig = {}
    with torch.no_grad():
        for q, (e, ar) in Q.items():
            outs = [run(j, e, ar) for j in js]; hq, hgq, aq, pq = outs[0]
            deltas = [pq - hq] + [(one(o[3]) - one(o[0])) @ maps[s + 1] for s, o in enumerate(outs[1:])]; D = torch.stack(deltas)
            sig[q] = {"idm": ((g(feat(hq, pq)) - (aq - mu_a) / sd_a) ** 2).mean(-1), "disagree": D.var(0).sum(-1).sqrt(), "density": torch.cdist(key(hq, aq), K).topk(5, largest=False).values.mean(-1), "move": ((pq - hq) ** 2).sum(-1).sqrt()}
            if q == "real": perr = ((pq - hgq) ** 2).sum(-1)
    r = {"env": env, "n_test": int(len(te)), "state_space_shared_maxdiff": same}
    for s in ("idm", "disagree", "density", "move"):
        r[s] = {"wrong": spearman(sig["real"][s], perr), **{q: auroc(sig["real"][s], sig[q][s]) for q in Q if q != "real"}}
    rep[f"{env}/{base}"] = r; json.dump(rep, open(out, "w"), indent=1); print(f"{env}/{base}", json.dumps({k: ({a: round(b, 2) for a, b in v.items()} if isinstance(v, dict) else v) for k, v in r.items()}), flush=True)
print("saved")
