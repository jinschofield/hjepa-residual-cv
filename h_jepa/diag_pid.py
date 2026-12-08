"""Nonlinear decomposition of the predicted displacement on the state x action grid (Oct 26 Q14 info probe 2).  usage: diag_pid.py ENV ARM [ARM ...]
Grid as in diag_stationarity.py but larger (N states x M actions, length 2).  Fit MLPs on a training block (first 80% of states x first 80% of actions) and
score R^2 on the held-out block (new states x new actions): f(u) alone, g(h) alone, additive f(u)+g(h), and the joint model of [h,u].
unique-to-action ~ R2_u, unique-to-state ~ R2_h, synergy ~ R2_joint - R2_additive (the nonlinear analogue of the interaction share I/T).  Merges into results/diag/pid.json."""
import json, os, sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
H = os.environ["HJEPA_HOME"]; dev = os.environ.get("PL_DEV", "cuda"); env, arms = sys.argv[1], sys.argv[2:]; N, M = int(os.environ.get("PID_N", 400)), int(os.environ.get("PID_M", 80))
vc = Cache(f"{H}/l3cache/{'l1_val.pt' if env == 'ant' else 'pusht_l1_val.pt'}", dev); g = torch.Generator(device="cpu").manual_seed(0)
starts = torch.cat([torch.arange(vc.off[e], vc.off[e] + vc.T2[e] - 3, device=dev) for e in vc.eps if vc.T2[e] > 3]); starts = starts[torch.randperm(len(starts), generator=g)[:N].to(dev)]
out = f"{H}/results/diag/pid.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
def r2(pred, y): return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
def fit(Xtr, Ytr, Xte, additive=None, hidden=256, epochs=int(os.environ.get("PID_EPOCHS", 200))):
    torch.manual_seed(0); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-6
    def net(i): return nn.Sequential(nn.Linear(i, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, Ytr.shape[1]))
    if additive is None: f = net(Xtr.shape[1]); fwd = lambda x: f(x); params = f.parameters()
    else: k = additive; f, gn = net(k), net(Xtr.shape[1] - k); fwd = lambda x: f(x[:, :k]) + gn(x[:, k:]); params = list(f.parameters()) + list(gn.parameters())
    opt = torch.optim.Adam(params, 1e-3); Xn, Yn = (Xtr - mu) / sd, (Ytr - ym) / ys; bs = 512
    for ep in range(epochs):
        perm = torch.randperm(len(Xn))
        for i in range(0, len(Xn), bs):
            idx = perm[i:i + bs]; loss = ((fwd(Xn[idx]) - Yn[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return fwd((Xte - mu) / sd) * ys + ym
for arm in arms:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j2 = m.get_level(2); d_max = int(j2.seg_d_max)
    with torch.no_grad():
        emb, act = vc.span(starts, 3); n = emb.shape[0]; h = j2.encoder.encode_info({"x": emb[:, :1]}, key="x")["embed"].view(n, -1)
        q = j2.get_latent_action_queue().float().to(dev); u = q[torch.randperm(q.shape[0], generator=g)[:M].to(dev)]; mm = u.shape[0]
        cond = j2.action_embed(u[None]) + j2.dur_embed(torch.full((1, mm, 1), 2 / d_max, device=dev)); Ds = []
        for i in range(0, n, 64):
            hh = h[i:i + 64, None].expand(-1, mm, -1).reshape(-1, 1, h.shape[-1]); cc = cond.expand(hh.shape[0] // mm, mm, -1).reshape(-1, 1, h.shape[-1])
            o = j2.predict(hh, cc)[:, -1].view(-1, mm, h.shape[-1]).float()
            Ds.append(o + j2.action_effect(u[None].expand(o.shape[0], mm, -1), torch.full((o.shape[0], mm), 2, device=dev)).float() if getattr(j2, "factored", False) else o - hh[:, 0].view(-1, mm, h.shape[-1]).float())
        D = torch.cat(Ds).cpu(); h = h.float().cpu(); u = u.cpu()
    ntr, mtr = int(0.8 * n), int(0.8 * mm); hi = torch.arange(n)[:, None].expand(n, mm); ui = torch.arange(mm)[None].expand(n, mm)
    X = torch.cat([u[ui.reshape(-1)], h[hi.reshape(-1)]], 1); Y = D.reshape(-1, D.shape[-1]); tr = ((hi < ntr) & (ui < mtr)).reshape(-1); te = ((hi >= ntr) & (ui >= mtr)).reshape(-1)
    r = {"env": env, "N": n, "M": mm, "factored": bool(getattr(j2, "factored", False)), "n_train_pairs": int(tr.sum()), "n_test_pairs": int(te.sum())}
    r["R2_u"] = r2(fit(X[tr][:, :4], Y[tr], X[te][:, :4]), Y[te]); r["R2_h"] = r2(fit(X[tr][:, 4:], Y[tr], X[te][:, 4:]), Y[te])
    r["R2_additive"] = r2(fit(X[tr], Y[tr], X[te], additive=4), Y[te]); r["R2_joint"] = r2(fit(X[tr], Y[tr], X[te]), Y[te])
    r["synergy_share"] = r["R2_joint"] - r["R2_additive"]; r["unique_u_proxy"] = r["R2_additive"] - r["R2_h"]; r["unique_h_proxy"] = r["R2_additive"] - r["R2_u"]
    rep[f"{env}/{arm}"] = r; print(f"{env}/{arm}", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True); os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(out, "w"), indent=1)
os.makedirs(f"{H}/results/diag", exist_ok=True); prev = json.load(open(out)) if os.path.exists(out) else {}; prev.update(rep); json.dump(prev, open(out, "w"), indent=1); print("saved (merged)")
