"""Inverse model for the planner's off-chart cost on the AUTHORS' unsegmented two-level model (Nov 26).  usage: fit_offchart_plain.py ENV
g(h, f(h, u)) -> u on the model's own one-step predictions, for real level-1 windows chunked at the level's own stride.
Saves ckpts/ENV/<ENV>_hjepa_l2/seed42/offchart_idm.pt in the format JEPA.rollout loads."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; torch.manual_seed(0); name = f"{env}_hjepa_l2"
vc = Cache(os.environ.get("FIT_CACHE") or f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_train.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", "cpu")
j = torch.load(f"{H}/ckpts/{env}/{name}/seed42/{name}_object.ckpt", map_location="cpu", weights_only=False).eval().get_level(2)
stride = int(getattr(j, "temporal_stride", 2)); win = int(getattr(j, "temporal_window_size", 1)); span = stride * 3 + 2; print("stride", stride, "window", win, "level", getattr(j, "level", None), flush=True)
starts = torch.cat([torch.arange(0, max(vc.T2[e] - span, 0), stride) + vc.off[e] for e in vc.eps]) if hasattr(vc, "off") else None
if starts is None:
    from train_l3 import table_items
    from segmentation import BoundaryTable
    starts, _ = table_items(BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {stride: 1.0}, 123), vc, span)
pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(6000, starts.numel()), replace=False)); emb, act = vc.span(starts[pick], span)
with torch.no_grad():
    ci = j._chunk_temporal_info({"x": emb.float(), "action": act.float()}, key="x", stride=stride, window_size=win)
    B = ci["x"].shape[0]; h = j.encoder.encode_info(ci, key="x", allow_cls_token=win <= 1)["embed"].view(B, -1, j.encoder.encode_info(ci, key="x", allow_cls_token=win <= 1)["embed"].shape[-1]).float()
    u = j.action_encoder(ci["action"]).float(); c = j.action_embed(u); print("h", tuple(h.shape), "u", tuple(u.shape), "c", tuple(c.shape), flush=True)
    h0, a = h[:, 0], u[:, 0]; p = torch.cat([j.predict(h0[i:i + 1024, None], c[i:i + 1024, :1])[:, 0] for i in range(0, B, 1024)]).float(); hg = h[:, 1]
    print("one-step error relative to the move: %.3f" % float(((p - hg) ** 2).sum(-1).mean() / ((hg - h0) ** 2).sum(-1).mean()), flush=True)
n = len(h0); ntr = int(0.7 * n); mu_h, sd_h = h0[:ntr].mean(0), h0[:ntr].std(0) + 1e-6; mu_a, sd_a = a[:ntr].mean(0), a[:ntr].std(0) + 1e-6
X = torch.cat([(h0 - mu_h) / sd_h, (p - h0) / sd_h], -1); Y = (a - mu_a) / sd_a
g = torch.nn.Sequential(torch.nn.Linear(X.shape[-1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, Y.shape[-1])); opt = torch.optim.Adam(g.parameters(), 1e-3, weight_decay=1e-4)
for it in range(2000):
    idx = torch.randint(0, ntr, (256,)); loss = ((g(X[idx]) - Y[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): tr, te = float(((g(X[:ntr]) - Y[:ntr]) ** 2).mean()), float(((g(X[ntr:]) - Y[ntr:]) ** 2).mean())
o = f"{H}/ckpts/{env}/{name}/seed42/offchart_idm.pt"; torch.save({"g": g.state_dict(), "in": X.shape[-1], "out": Y.shape[-1], "mu_h": mu_h, "sd_h": sd_h, "mu_a": mu_a, "sd_a": sd_a, "fit_err": tr, "check_err": te, "n": n}, o)
print(f"{env}/{name}: n {n} fit error {tr:.3f} held-out error {te:.3f} -> {o}", flush=True)
