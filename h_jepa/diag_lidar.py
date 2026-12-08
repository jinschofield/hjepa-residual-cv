"""LiDAR-style measures on the cached validation latents (Thilak et al. 2023: effective rank of the LDA matrix Sw^-1/2 Sb Sw^-1/2 instead of the
raw covariance).  Goal LiDAR: classes = ground-truth position cells (AntMaze xy, k-means into C cells), so Sb = scatter of the class means
(position signal) and Sw = scatter within a cell (pose, velocity, history: nuisance for navigation).  Reports LiDAR, RankMe (raw effective rank),
the between/within trace ratio, and a ridge linear probe of xy from the latent (held-out episodes) as the quantity LiDAR is meant to track.
usage: diag_lidar.py ENV NAME [NAME ...]   (reads l3cache/spec_<NAME>_l{1,2}_val.pt written by diag_spectrum.py)  -> results/diag/lidar.json"""
import json, os, sys, numpy as np, torch, h5py
H = os.environ["HJEPA_HOME"]; env, names = sys.argv[1], sys.argv[2:]; C = int(os.environ.get("LIDAR_CELLS", 64)); FS = 5; STRIDE2 = 2; DELTA = 1e-4
out = f"{H}/results/diag/lidar.json"
H5_VAL = {"ant": "visual_antmaze_medium_stitch_val.h5", "pusht": "pusht_expert_val.h5", "cube": "cube_single_expert_val.h5", "fourroom": "fourroom_tp35_d1_val.h5"}; h5 = h5py.File(f"{H}/{H5_VAL[env]}", "r"); ep_off = h5["ep_offset"][:]; ep_len = h5["ep_len"][:]
def kmeans(X, k, iters=60, seed=0):
    g = torch.Generator().manual_seed(seed); Cc = X[torch.randperm(len(X), generator=g)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(X, Cc).argmin(1)
        for j in range(k):
            m = a == j
            if m.any(): Cc[j] = X[m].mean(0)
    return Cc
def eff_rank(ev):
    ev = ev.clamp_min(0); p = ev / ev.sum(); p = p[p > 0]; return float((-(p * p.log()).sum()).exp())
def lidar(Z, y, k):
    """Z (n, d) latents, y (n,) class ids in 0..k-1."""
    Z = Z.double(); mu = Z.mean(0); means, Sw, counts = [], torch.zeros(Z.shape[1], Z.shape[1], dtype=torch.float64), []
    for j in range(k):
        m = y == j
        if m.sum() < 2: continue
        Zj = Z[m]; mj = Zj.mean(0); means.append(mj); counts.append(int(m.sum())); R = Zj - mj; Sw += R.T @ R
    means = torch.stack(means); n_cls = len(means); Sw = Sw / max(1, sum(counts) - n_cls) + DELTA * torch.eye(Z.shape[1], dtype=torch.float64)
    Sb = ((means - mu).T @ (means - mu)) / max(1, n_cls - 1)
    ew, V = torch.linalg.eigh(Sw); W = V @ torch.diag(ew.clamp_min(1e-12).rsqrt()) @ V.T; M = W @ Sb @ W; ev = torch.linalg.eigvalsh(M)
    return {"lidar": eff_rank(ev), "rankme": eff_rank(torch.linalg.eigvalsh(((Z - mu).T @ (Z - mu)) / (len(Z) - 1))), "between_over_within_trace": float(Sb.trace() / Sw.trace()), "n_classes": n_cls, "lda_top8": [float(v) for v in ev.flip(0)[:8]]}
def ridge_r2(X, Y, tr, te, lam=1e-1):
    X = X.double(); Y = Y.double(); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; A = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, dtype=torch.float64)], 1)
    Wt = torch.linalg.solve(A[tr].T @ A[tr] + lam * torch.eye(A.shape[1], dtype=torch.float64), A[tr].T @ Y[tr]); P = A[te] @ Wt
    return float(1 - ((P - Y[te]) ** 2).sum() / ((Y[te] - Y[te].mean(0)) ** 2).sum())
rep = json.load(open(out)) if os.path.exists(out) else {}
for name in names:
    r = {"env": env, "cells": C}
    for level in (1, 2):
        p = f"{H}/l3cache/spec_{name}_l{level}_val.pt"
        if not os.path.exists(p): print("missing", p); continue
        d = torch.load(p, map_location="cpu", weights_only=False); emb = d["emb"].float(); eps = [int(e) for e in d["eps"]]; T2 = [int(t) for t in d["T2"]]; offs = [int(o) for o in d["offsets"]]
        step = FS * (STRIDE2 if level == 2 else 1); ep_id = np.concatenate([[e] * t for e, t in zip(eps, T2)]); kk = np.concatenate([np.arange(t) for t in T2])
        t = ep_off[ep_id] + kk * step; ok = kk * step < ep_len[ep_id]; t, ep_id, emb = t[ok], ep_id[ok], emb[torch.as_tensor(ok)]
        if env in ("ant", "fourroom"): G = torch.tensor(h5["xy"][:], dtype=torch.float32)[torch.as_tensor(t)]
        elif env == "cube": G = torch.cat([torch.tensor(h5["proprio_effector_pos"][:], dtype=torch.float32), torch.tensor(h5["privileged_block_0_pos"][:], dtype=torch.float32), torch.tensor(h5["proprio_gripper_opening"][:], dtype=torch.float32)], 1)[torch.as_tensor(t)]
        else:
            s = torch.tensor(h5["state"][:], dtype=torch.float32)[torch.as_tensor(t)]; o = torch.tensor(h5["block_ori"][:], dtype=torch.float32)[torch.as_tensor(t)]; G = torch.cat([s[:, :4], o[:, :2]], 1)
        Gn = (G - G.mean(0)) / (G.std(0) + 1e-6); cents = kmeans(Gn, C); y = torch.cdist(Gn, cents).argmin(1)
        eps_u = np.unique(ep_id); rng = np.random.default_rng(0); te_eps = set(rng.choice(eps_u, len(eps_u) // 5, replace=False)); te = torch.as_tensor(np.isin(ep_id, list(te_eps))); tr = ~te
        res = lidar(emb, y, C); res["probe_r2"] = ridge_r2(emb, G, tr, te); res["n"] = int(len(emb))
        # a nuisance-only control: classes drawn at random (LiDAR of noise labels), so that the scale of 'signal' is read against it
        yr = torch.randint(C, (len(emb),), generator=torch.Generator().manual_seed(1)); res["lidar_random_classes"] = lidar(emb, yr, C)["lidar"]
        r[f"level{level}"] = res; print(name, "level", level, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "lda_top8"}, flush=True)
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{name}"] = r; json.dump(rep, open(out, "w"), indent=1)
print("saved", out)
