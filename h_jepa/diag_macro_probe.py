"""Macro-action latent probe (Nov 5).  usage: diag_macro_probe.py ENV ARM [ARM ...]      (AntMaze: ground truth is the ant's xy)
Question: does the level-2 macro-action latent encode how far a segment reaches, separately from which way it goes?
For each arm, on the level-1 validation cache with a common uniform random table (lengths 1..3, seed 123), first segment of each item:
  lat : the pooled macro-action latent (action encoder output, before the duration embedding)
  c   : the conditioning the predictor reads (action_embed(lat) + dur_embed(d))
  h   : the level-2 state latent at the segment start
Targets from the dataset: dxy = xy(end) - xy(start) in maze units; dist = |dxy|; dir = dxy / dist; the true length d; xy(start).
Read-outs: ridge regression (lambda chosen on a held-out quarter of the training episodes), fitted on half the episodes, scored on the other half;
one small MLP for the non-linear version of the dxy read-out.  Merges into results/diag/macro_probe.json."""
import json, os, sys, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; dev = "cuda" if torch.cuda.is_available() else "cpu"; env = sys.argv[1]; arms = sys.argv[2:]
CACHE = {"ant": ("l1_val.pt", "visual_antmaze_medium_stitch_val.h5")}[env]
vc = Cache(f"{H}/l3cache/{CACHE[0]}", dev); n_steps = {e: vc.T2[e] for e in vc.eps}
f = h5py.File(f"{H}/{CACHE[1]}", "r"); XY = torch.tensor(f["xy"][:], dtype=torch.float32, device=dev); EP_OFF = f["ep_offset"][:]; EP_LEN = f["ep_len"][:]
uni = BoundaryTable.random_lengths(n_steps, {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, 123)
offs_sorted = np.array(sorted(vc.off.values())); eps_by_off = [e for e, _ in sorted(vc.off.items(), key=lambda kv: kv[1])]
out = f"{H}/results/diag/macro_probe.json"; rep = json.load(open(out)) if os.path.exists(out) else {}

def targets(starts, L):
    s = starts.cpu().numpy(); k = np.searchsorted(offs_sorted, s, side="right") - 1
    ep = np.array([eps_by_off[i] for i in k]); t = s - offs_sorted[k]; fs = EP_LEN[ep] // np.array([vc.T2[e] for e in ep])
    raw0 = EP_OFF[ep] + t * fs; raw1 = EP_OFF[ep] + (t + L.cpu().numpy()) * fs
    raw0, raw1 = torch.as_tensor(raw0, device=dev), torch.as_tensor(raw1, device=dev)
    return XY[raw0], XY[raw1] - XY[raw0], torch.as_tensor(ep, device=dev)

def ridge_fit(X, Y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = (X - mu) / sd; Xs = torch.cat([Xs, torch.ones(len(Xs), 1, device=dev)], 1)
    A = Xs.T @ Xs + lam * torch.eye(Xs.shape[1], device=dev); A[-1, -1] -= lam
    W = torch.linalg.solve(A, Xs.T @ Y); return (mu, sd, W)
def ridge_pred(m, X): mu, sd, W = m; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, device=dev)], 1); return Xs @ W
def r2(Y, P): return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
def ridge(Xtr, Ytr, Xte, Yte, score):
    n = len(Xtr); q = n * 3 // 4; best = None
    for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        m = ridge_fit(Xtr[:q], Ytr[:q], lam); s = score(Ytr[q:], ridge_pred(m, Xtr[q:]))
        if best is None or s > best[0]: best = (s, lam)
    m = ridge_fit(Xtr, Ytr, best[1]); return score(Yte, ridge_pred(m, Xte)), m
def cos_score(Y, P): return float(torch.nn.functional.cosine_similarity(P, Y, dim=1).mean())
def acc_score(Y, P): return float((P.argmax(1) == Y.argmax(1)).float().mean())
def mlp(Xtr, Ytr, Xte, Yte, steps=400):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, Ytr.shape[1])).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad(); loss = ((net((Xtr - mu) / sd) - Ytr) ** 2).mean(); loss.backward(); opt.step()
    with torch.no_grad(): return r2(Yte, net((Xte - mu) / sd))

for arm in arms:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    starts, lens = table_items(uni, vc, 10); L = lens[:, 0]; keep = L <= d_max; starts, L = starts[keep], L[keep]
    H0, C0, LAT = [], [], []
    with torch.no_grad():
        for i in range(0, starts.numel(), 2048):
            emb, act = vc.span(starts[i:i + 2048], 10); h, c, lat = segment_states_and_actions(j, emb, act, L[i:i + 2048, None], d_max)
            H0.append(h[:, 0].float()); C0.append(c[:, 0].float()); LAT.append(lat[:, 0].float())
    h0, c0, lat = torch.cat(H0), torch.cat(C0), torch.cat(LAT); xy0, dxy, ep = targets(starts, L)
    dist = dxy.norm(dim=1, keepdim=True); ok = dist[:, 0] > 1e-3; dirn = dxy / dist.clamp_min(1e-6)
    ep_list = sorted(set(ep.tolist())); tr_eps = torch.tensor(ep_list[0::2], device=dev); tr = torch.isin(ep, tr_eps); te = ~tr
    onehot = torch.nn.functional.one_hot(L - 1, d_max).float()
    r = {"env": env, "d_max": d_max, "n_train": int(tr.sum()), "n_test": int(te.sum()), "lengths_present": sorted(set(L.tolist())), "macro_dim": lat.shape[1], "state_dim": h0.shape[1]}
    feats = {"lat": lat, "c": c0, "h": h0, "h+lat": torch.cat([h0, lat], 1)}
    for name, X in feats.items():
        d = {}
        d["dxy_r2"], _ = ridge(X[tr], dxy[tr], X[te], dxy[te], r2)
        d["dist_r2"], wd = ridge(X[tr], dist[tr], X[te], dist[te], r2)
        d["dir_cos"], wr = ridge(X[tr & ok], dirn[tr & ok], X[te & ok], dirn[te & ok], cos_score)
        if len(r["lengths_present"]) > 1:
            d["len_acc"], _ = ridge(X[tr], onehot[tr], X[te], onehot[te], acc_score); d["len_chance"] = float(onehot[te].mean(0).max())
        m2 = (L == 2); trm, tem = tr & m2, te & m2 & ok                      # within true length 2: reach in space varies only through speed
        d["len2_dist_r2"], _ = ridge(X[trm], dist[trm], X[te & m2], dist[te & m2], r2); d["len2_dir_cos"], _ = ridge(X[trm & ok], dirn[trm & ok], X[tem], dirn[tem], cos_score)
        if name in ("lat", "h+lat"): d["dxy_r2_mlp"] = mlp(X[tr], dxy[tr], X[te], dxy[te])
        if name == "lat":
            Wd = wd[2][:-1, 0]; Wr = wr[2][:-1]; d["dist_dir_readout_abs_cos"] = [float(torch.nn.functional.cosine_similarity(Wd, Wr[:, k], dim=0).abs()) for k in range(2)]
        r[name] = d
    r["h_xy0_r2"], _ = ridge(h0[tr], xy0[tr], h0[te], xy0[te], r2)
    r["dist_by_len_mean"] = {int(k): float(dist[L == k].mean()) for k in r["lengths_present"]}
    rep[f"{env}/{arm}"] = r; print(f"{env}/{arm}", json.dumps(r), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print("saved")
