"""Is a top-level action a move with a duration? Temporal consistency, CPU diagnostic (Nov 25).  usage: diag_consist.py ENV ARM [...]
On validation spans of three lower steps, with the arm's own macro-action latents for each segmentation of the same real behaviour:
  long2 vs 1+1      ||step(h0, a[0:2]) - step(step(h0, a[0:1]), a[1:2])||^2 / ||h2 - h0||^2     (one action of length 2 against two of length 1)
  long3 vs 1+2, 2+1, 1+1+1   the same over three lower steps, relative to ||h3 - h0||^2
  err_*             each route's own error against the true end state, same normalisation
  shuffled          the same inconsistency when the composed route uses the latents of a DIFFERENT span (the level a model with no
                    notion of duration would sit at); consistency_gain = 1 - consistent / shuffled
Merges into results/diag/consist.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; arms = sys.argv[2:]; torch.manual_seed(0)
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", "cpu")
tab = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {3: 1.0}, 123); out = f"{H}/results/diag/consist.json"
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    if d_max < 3: print("skip (d_max < 3)", arm, flush=True); continue
    starts, _ = table_items(tab, vc, 3 + 2, n_segments=1); pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(2000, starts.numel()), replace=False)); emb, act = vc.span(starts[pick], 3 + 2); B = emb.shape[0]
    def seg(lens):
        with torch.no_grad(): return segment_states_and_actions(j, emb, act, torch.tensor(lens).long()[None].expand(B, -1), d_max)
    def step(h, c, lat, d):
        e = torch.cat([j.predict(h[i:i + 1024, None], c[i:i + 1024, None])[:, 0] for i in range(0, len(h), 1024)])
        return e if not fact else j.factored_combine(h[:, None], lat[:, None], torch.full((h.shape[0], 1), float(d)), e[:, None])[:, 0]
    def route(lens, perm=None):
        h, c, lat = seg(lens); cur = h[:, 0].float()
        for k, d in enumerate(lens):
            ck_, lk = c[:, k].float(), lat[:, k].float()
            if perm is not None: ck_, lk = ck_[perm], lk[perm]
            cur = step(cur, ck_, lk, d)
        return cur, h
    with torch.no_grad():
        perm = torch.randperm(B); r = {"env": env, "factored": fact, "n": int(B), "d_max": d_max}
        p2, h = route([2, 1]); h0, h2, h3 = h[:, 0].float(), h[:, 1].float(), h[:, 2].float()
        # two lower steps: [2] against [1, 1]; read the state after two lower steps
        h_a, c_a, l_a = seg([2, 1]); long2 = step(h0, c_a[:, 0].float(), l_a[:, 0].float(), 2)
        h_b, c_b, l_b = seg([1, 1, 1]); mid = step(h0, c_b[:, 0].float(), l_b[:, 0].float(), 1); comp2 = step(mid, c_b[:, 1].float(), l_b[:, 1].float(), 1)
        comp2_sh = step(step(h0, c_b[perm, 0].float(), l_b[perm, 0].float(), 1), c_b[perm, 1].float(), l_b[perm, 1].float(), 1)
        b2 = ((h2 - h0) ** 2).sum(-1); rel = lambda x, y, b: float((((x - y) ** 2).sum(-1) / b).median())
        r["incons_2_vs_11"] = rel(long2, comp2, b2); r["incons_2_vs_11_shuffled"] = rel(long2, comp2_sh, b2); r["gain_2"] = 1 - r["incons_2_vs_11"] / r["incons_2_vs_11_shuffled"]
        r["err_long2"] = rel(long2, h2, b2); r["err_11"] = rel(comp2, h2, b2)
        # three lower steps
        b3 = ((h3 - h0) ** 2).sum(-1); long3, _ = route([3]); r12, _ = route([1, 2]); r21, _ = route([2, 1]); r111, _ = route([1, 1, 1]); r111_sh, _ = route([1, 1, 1], perm)
        r["incons_3_vs_12"] = rel(long3, r12, b3); r["incons_3_vs_21"] = rel(long3, r21, b3); r["incons_3_vs_111"] = rel(long3, r111, b3); r["incons_12_vs_21"] = rel(r12, r21, b3)
        r["incons_3_vs_111_shuffled"] = rel(long3, r111_sh, b3); r["gain_3"] = 1 - r["incons_3_vs_111"] / r["incons_3_vs_111_shuffled"]
        r["err_long3"] = rel(long3, h3, b3); r["err_111"] = rel(r111, h3, b3); r["err_12"] = rel(r12, h3, b3)
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1); print(f"{env}/{arm}", json.dumps(r), flush=True)
print("saved")
