"""Semantic decoding of the macro-action latent (compositionality step 4, Oct 26).  usage: diag_usem.py ENV ARM [ARM ...]
From the level-1 TRAIN cache: segments of fixed length 2 (10 env steps); u = the arm's 4-d macro-action latent of the segment, h = its level-2
state at the start; ground truth from the h5: AntMaze dxy (agent displacement); Push-T d_agent_xy, d_block_xy, d_block_angle, block_moved.
Held-out R^2 (episodes split 80/20) of ridge and MLP regressions u -> target, h -> target, [h, u] -> target; balanced accuracy for block_moved.
Merges into results/diag/usem.json."""
import json, os, sys, numpy as np, torch, torch.nn as nn, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = os.environ.get("PL_DEV", "cuda"); env, arms = sys.argv[1], sys.argv[2:]; NMAX = int(os.environ.get("USEM_N", 30000)); FS = 5
CACHE_TR = {"ant": "l1_train.pt", "pusht": "pusht_l1_train.pt", "cube": "cube_l1_train.pt"}; H5_TR = {"ant": "visual_antmaze_medium_explore_stitch_train.h5", "pusht": "pusht_expert_train.h5", "cube": "cube_single_expert_train.h5"}
vc = Cache(f"{H}/l3cache/{CACHE_TR[env]}", dev); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
starts, lens = table_items(vt, vc, 1 + 3 * 2); g = torch.Generator().manual_seed(0); sel = torch.randperm(starts.numel(), generator=g)[:NMAX]; starts, lens = starts[sel], lens[sel]
eps_sorted = sorted(vc.off, key=lambda e: vc.off[e]); offs = torch.tensor([vc.off[e] for e in eps_sorted]); ep_pos = torch.searchsorted(offs, starts.cpu(), right=True) - 1
ep_id = torch.tensor([eps_sorted[int(i)] for i in ep_pos]); k = starts.cpu() - offs[ep_pos]                                     # episode id, level-1 step of the segment start
h5 = h5py.File(f"{H}/{H5_TR[env]}", "r"); ep_off = h5["ep_offset"][:]; ep_len = h5["ep_len"][:]
t0 = ep_off[ep_id.numpy()] + k.numpy() * FS; t1 = t0 + 2 * FS; ok = (k.numpy() + 2) * FS < ep_len[ep_id.numpy()]
t0, t1, ep_id, starts, lens = t0[ok], t1[ok], ep_id[ok], starts[torch.as_tensor(ok)], lens[torch.as_tensor(ok)]
def rows(key, idx): return torch.tensor(np.stack([h5[key][int(i)] for i in idx]), dtype=torch.float32)
if env == "ant":
    xy0, xy1 = rows("xy", t0), rows("xy", t1); targets = {"d_xy": xy1 - xy0, "dist": (xy1 - xy0).norm(dim=1, keepdim=True)}
elif env == "cube":
    e0, e1 = rows("proprio_effector_pos", t0), rows("proprio_effector_pos", t1); b0, b1 = rows("privileged_block_0_pos", t0), rows("privileged_block_0_pos", t1); g0, g1 = rows("proprio_gripper_opening", t0), rows("proprio_gripper_opening", t1)
    targets = {"d_effector_xyz": e1 - e0, "d_block_xyz": b1 - b0, "d_gripper_opening": g1 - g0, "block_moved": ((b1 - b0).norm(dim=1) > 0.01).float()[:, None]}
else:
    s0, s1 = rows("state", t0), rows("state", t1); o0, o1 = rows("block_ori", t0), rows("block_ori", t1)
    ang = lambda o: torch.atan2(o[:, 1], o[:, 0]); dang = torch.remainder(ang(o1) - ang(o0) + np.pi, 2 * np.pi) - np.pi
    targets = {"d_agent_xy": s1[:, :2] - s0[:, :2], "d_block_xy": s1[:, 2:4] - s0[:, 2:4], "d_block_angle": dang[:, None], "block_moved": ((s1[:, 2:4] - s0[:, 2:4]).norm(dim=1) > 2.0).float()[:, None]}
eps_u = ep_id.unique(); te_eps = eps_u[torch.randperm(len(eps_u), generator=g)[: len(eps_u) // 5]]; test = torch.isin(ep_id, te_eps); tr, te = ~test, test
out = f"{H}/results/diag/usem.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
def r2(p, y): return float(1 - ((p - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
def bacc(p, y): p = (p > 0.5).float(); return float(0.5 * ((p[y == 1] == 1).float().mean() + (p[y == 0] == 0).float().mean()))
def ridge(X, Y, Xt, lam=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1); Xts = torch.cat([(Xt - mu) / sd, torch.ones(len(Xt), 1)], 1)
    return Xts @ torch.linalg.solve(Xs.T @ Xs + lam * torch.eye(Xs.shape[1]), Xs.T @ Y)
def mlp(X, Y, Xt, hidden=256, epochs=int(os.environ.get("USEM_EPOCHS", 200))):
    torch.manual_seed(0); mu, sd = X.mean(0), X.std(0) + 1e-6; ym, ys = Y.mean(0), Y.std(0) + 1e-6
    f = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, Y.shape[1])).to(dev); opt = torch.optim.Adam(f.parameters(), 1e-3)
    Xn, Yn = ((X - mu) / sd).to(dev), ((Y - ym) / ys).to(dev); bs = 512
    for ep in range(epochs):
        perm = torch.randperm(len(Xn), device=dev)
        for i in range(0, len(Xn), bs):
            idx = perm[i:i + bs]; loss = ((f(Xn[idx]) - Yn[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return (f(((Xt - mu) / sd).to(dev)).cpu() * ys + ym)
for arm in arms:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    hs, us = [], []
    with torch.no_grad():
        for i in range(0, starts.numel(), 2048):
            emb, act = vc.span(starts[i:i + 2048], 1 + 3 * 2); h, c, u = segment_states_and_actions(j, emb, act, lens[i:i + 2048], d_max); hs.append(h[:, 0].float().cpu()); us.append(u[:, 0].float().cpu())
    h0 = torch.cat(hs); u = torch.cat(us); r = {"env": env, "n_train": int(tr.sum()), "n_test": int(te.sum()), "factored": bool(getattr(j, "factored", False))}
    for tname, Y in targets.items():
        bacc_t = tname == "block_moved"
        for iname, X in (("u", u), ("h", h0), ("hu", torch.cat([h0, u], 1))):
            for fit, fn in (("ridge", ridge), ("mlp", mlp)):
                p = fn(X[tr], Y[tr], X[te]); r[f"{tname}:{iname}:{fit}"] = bacc(p, Y[te]) if bacc_t else r2(p, Y[te])
        sh = torch.randperm(len(u), generator=g); r[f"{tname}:u_shuffled:mlp"] = (bacc if tname == "block_moved" else r2)(mlp(u[sh][tr], Y[tr], u[sh][te]), Y[te])
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1); print(arm, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
print("saved", out)
