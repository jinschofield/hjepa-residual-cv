"""Compositionality step 5 (data-only, Oct 27): can macro-action latents be grouped by semantic meaning, and do the groups compose?
usage: diag_ucluster.py ENV ARM [ARM ...]   (same data path as diag_usem.py: level-1 TRAIN cache, fixed length-2 segments = 10 env steps)
Per arm: k-means (k in K) on u (4-d); for each k, 'coherence' of the true outcome under the grouping = 1 - within-cluster variance / total
variance of the true change (AntMaze d_xy; Push-T d_agent_xy and d_block_xy), on held-out episodes; the same for groupings by the state h
(k-means on h) and by random labels, so that u-clusters can be compared with state-clusters.  Composition: for two consecutive
segments (k, k+2 level-1 blocks) the sum of the two cluster mean changes against the true 20-step change (R^2), next to the oracle
sum of the two single true changes (the ceiling) and the one-segment cluster mean alone.  Merges into results/diag/ucluster.json."""
import json, os, sys, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = os.environ.get("PL_DEV", "cuda"); env, arms = sys.argv[1], sys.argv[2:]; NMAX = int(os.environ.get("UCL_N", 40000)); FS = 5; K = (4, 8, 16, 32)
CACHE_TR = {"ant": "l1_train.pt", "pusht": "pusht_l1_train.pt", "cube": "cube_l1_train.pt"}; H5_TR = {"ant": "visual_antmaze_medium_explore_stitch_train.h5", "pusht": "pusht_expert_train.h5", "cube": "cube_single_expert_train.h5"}
vc = Cache(f"{H}/l3cache/{CACHE_TR[env]}", dev); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
starts, lens = table_items(vt, vc, 1 + 3 * 2); g = torch.Generator().manual_seed(0); sel = torch.randperm(starts.numel(), generator=g)[:NMAX]; starts, lens = starts[sel], lens[sel]
eps_sorted = sorted(vc.off, key=lambda e: vc.off[e]); offs = torch.tensor([vc.off[e] for e in eps_sorted]); ep_pos = torch.searchsorted(offs, starts.cpu(), right=True) - 1
ep_id = torch.tensor([eps_sorted[int(i)] for i in ep_pos]); k = starts.cpu() - offs[ep_pos]
h5 = h5py.File(f"{H}/{H5_TR[env]}", "r"); ep_off = h5["ep_off" + "set"][:]; ep_len = h5["ep_len"][:]
# keep segments whose FOLLOWING segment (k+2 blocks) also lies in the episode, so that composition can be measured on the same rows
ok = (k.numpy() + 4) * FS < ep_len[ep_id.numpy()]
t0 = ep_off[ep_id.numpy()] + k.numpy() * FS; t1 = t0 + 2 * FS; t2 = t0 + 4 * FS
t0, t1, t2, ep_id, starts, lens = t0[ok], t1[ok], t2[ok], ep_id[ok], starts[torch.as_tensor(ok)], lens[torch.as_tensor(ok)]
def rows(key, idx): return torch.tensor(np.stack([h5[key][int(i)] for i in idx]), dtype=torch.float32)
if env == "ant":
    xy0, xy1, xy2 = rows("xy", t0), rows("xy", t1), rows("xy", t2); targets = {"d_xy": (xy1 - xy0, xy2 - xy1)}
elif env == "cube":
    e0, e1, e2 = rows("proprio_effector_pos", t0), rows("proprio_effector_pos", t1), rows("proprio_effector_pos", t2); b0, b1, b2 = rows("privileged_block_0_pos", t0), rows("privileged_block_0_pos", t1), rows("privileged_block_0_pos", t2)
    targets = {"d_effector_xyz": (e1 - e0, e2 - e1), "d_block_xyz": (b1 - b0, b2 - b1)}
else:
    s0, s1, s2 = rows("state", t0), rows("state", t1), rows("state", t2)
    targets = {"d_agent_xy": (s1[:, :2] - s0[:, :2], s2[:, :2] - s1[:, :2]), "d_block_xy": (s1[:, 2:4] - s0[:, 2:4], s2[:, 2:4] - s1[:, 2:4])}
eps_u = ep_id.unique(); te_eps = eps_u[torch.randperm(len(eps_u), generator=g)[: len(eps_u) // 5]]; te = torch.isin(ep_id, te_eps); tr = ~te
out = f"{H}/results/diag/ucluster.json"; rep = json.load(open(out)) if os.path.exists(out) else {}

def kmeans(X, kk, iters=50, seed=0):
    gk = torch.Generator().manual_seed(seed); C = X[torch.randperm(len(X), generator=gk)[:kk]].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        for j in range(kk):
            m = a == j
            if m.any(): C[j] = X[m].mean(0)
    return C
def assign(X, C): return torch.cdist(X, C).argmin(1)
def coherence(lab_tr, lab_te, Y_tr, Y_te, kk):
    """1 - within-group variance / total variance on the test rows, group means fitted on the train rows."""
    mu = torch.stack([Y_tr[lab_tr == j].mean(0) if (lab_tr == j).any() else Y_tr.mean(0) for j in range(kk)])
    pred = mu[lab_te]; return float(1 - ((Y_te - pred) ** 2).sum() / ((Y_te - Y_te.mean(0)) ** 2).sum()), mu
for arm in arms:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    hs, us, us2 = [], [], []
    with torch.no_grad():
        for i in range(0, starts.numel(), 2048):
            emb, act = vc.span(starts[i:i + 2048], 1 + 3 * 2); h, c, u = segment_states_and_actions(j, emb, act, lens[i:i + 2048], d_max)
            hs.append(h[:, 0].float().cpu()); us.append(u[:, 0].float().cpu()); us2.append(u[:, 1].float().cpu())      # u of the segment and of the following one
    h0, u, u2 = torch.cat(hs), torch.cat(us), torch.cat(us2); r = {"env": env, "n_train": int(tr.sum()), "n_test": int(te.sum()), "factored": bool(getattr(j, "factored", False))}
    for kk in K:
        Cu = kmeans(u[tr], kk); Ch = kmeans(h0[tr], kk); lu_tr, lu_te = assign(u[tr], Cu), assign(u[te], Cu); lh_tr, lh_te = assign(h0[tr], Ch), assign(h0[te], Ch)
        lr_tr, lr_te = torch.randint(kk, (int(tr.sum()),), generator=g), torch.randint(kk, (int(te.sum()),), generator=g)
        sizes = torch.bincount(lu_tr, minlength=kk).float(); r[f"k{kk}:u_cluster_size_cv"] = float(sizes.std() / sizes.mean())
        for tname, (Y1, Y2) in targets.items():
            cu, mu_u = coherence(lu_tr, lu_te, Y1[tr], Y1[te], kk); ch, _ = coherence(lh_tr, lh_te, Y1[tr], Y1[te], kk); cr, _ = coherence(lr_tr, lr_te, Y1[tr], Y1[te], kk)
            r[f"k{kk}:{tname}:coh_u"] = cu; r[f"k{kk}:{tname}:coh_h"] = ch; r[f"k{kk}:{tname}:coh_random"] = cr
            # composition over two consecutive segments: sum of the two cluster means vs the true two-segment change (test rows)
            l2_te = assign(u2[te], Cu); Ysum = (Y1 + Y2)[te]; pred = mu_u[lu_te] + mu_u[l2_te]
            r[f"k{kk}:{tname}:compose_r2"] = float(1 - ((Ysum - pred) ** 2).sum() / ((Ysum - Ysum.mean(0)) ** 2).sum())
            r[f"k{kk}:{tname}:compose_first_only_r2"] = float(1 - ((Ysum - 2 * mu_u[lu_te]) ** 2).sum() / ((Ysum - Ysum.mean(0)) ** 2).sum())
            if kk == K[0]: r[f"{tname}:compose_oracle_r2"] = float(1 - ((Ysum - (Y1[te] + Y2[te])) ** 2).sum() / ((Ysum - Ysum.mean(0)) ** 2).sum())   # = 1 by construction, sanity
            if kk == 8: r[f"k8:{tname}:cluster_means"] = mu_u.tolist()
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1)      # re-read first: several jobs merge into this file; print(arm, {k_: round(v, 3) for k_, v in r.items() if isinstance(v, float)}, flush=True)
print("saved", out)
