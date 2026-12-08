"""Fit the inverse model used as the planner's off-chart cost (Nov 25).  usage: fit_offchart_idm.py ENV HELD ARM [ARM ...]
g(h, f(h, a)) -> a on the arm's own imagined transitions for real (state, action) segments of HELD lower steps from the validation cache
(70 % fit, 30 % check).  Saves ckpts/ENV/ARM/seed42/offchart_idm.pt with the weights and the standardisation statistics."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; held = int(sys.argv[2]); arms = sys.argv[3:]; torch.manual_seed(0)
vc = Cache(os.environ.get("FIT_CACHE") or f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", "cpu")
tab = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {held: 1.0}, 123)
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    j = torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max); span = 3 * held + 2
    starts, _ = table_items(tab, vc, span); pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(6000, starts.numel()), replace=False)); emb, act = vc.span(starts[pick], span)
    with torch.no_grad():
        h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 3), held, dtype=torch.long), d_max); h0, a = h[:, 0].float(), lat[:, 0].float(); L = torch.full((h0.shape[0], 1), float(held))
        cc = j.action_embed(a[:, None]) + j.dur_embed((L / d_max)[..., None]); p = torch.cat([j.predict(h0[i:i + 1024, None], cc[i:i + 1024])[:, 0] for i in range(0, len(h0), 1024)])
        if bool(getattr(j, "factored", False)): p = j.factored_combine(h0[:, None], a[:, None], L, p[:, None])[:, 0]
    n = len(h0); ntr = int(0.7 * n); mu_h, sd_h = h0[:ntr].mean(0), h0[:ntr].std(0) + 1e-6; mu_a, sd_a = a[:ntr].mean(0), a[:ntr].std(0) + 1e-6
    X = torch.cat([(h0 - mu_h) / sd_h, (p - h0) / sd_h], -1); Y = (a - mu_a) / sd_a
    g = torch.nn.Sequential(torch.nn.Linear(X.shape[-1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, Y.shape[-1])); opt = torch.optim.Adam(g.parameters(), 1e-3, weight_decay=1e-4)
    for it in range(2000):
        idx = torch.randint(0, ntr, (256,)); loss = ((g(X[idx]) - Y[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): tr, te = float(((g(X[:ntr]) - Y[:ntr]) ** 2).mean()), float(((g(X[ntr:]) - Y[ntr:]) ** 2).mean())
    o = f"{H}/ckpts/{env}/{arm}/seed42/offchart_idm.pt"; torch.save({"g": g.state_dict(), "in": X.shape[-1], "out": Y.shape[-1], "mu_h": mu_h, "sd_h": sd_h, "mu_a": mu_a, "sd_a": sd_a, "fit_err": tr, "check_err": te, "n": n}, o)
    print(f"{env}/{arm}: n {n} fit error {tr:.3f} held-out error {te:.3f} -> {o}", flush=True)
