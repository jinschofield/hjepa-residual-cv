"""Dec 5: can ground-truth distance be decoded better from the length-loss model?  CPU only.
Probes are FITTED on training episodes and SCORED on validation episodes; evaluation trips are not used.
A. Action code -> the real distance the segment travels.  Segments of length 1-3 (variable-length models) and length 2 only (all models).
   ridge from the code to |dxy| (straight-line move in position units) and to the length: held-out R2 (|dxy|), accuracy (length, rounded).
   Also ridge from [code, start state] to the dxy vector: held-out R2.
B. Pair of states -> the true distance between them.  States of length-2 windows of 12 segments; pairs (i, j) inside a window
   (same episode: steps apart = 2 (j - i) lower-level steps, xy straight distance) and pairs across episodes (xy distance only).
   1) the planner's own measure: squared state distance; 2) an MLP on [h_a, h_b, h_a - h_b] fitted on training pairs.
   Spearman rank correlation with the truth on held-out pairs, per range of true xy distance (in typical moves per segment):
   near (< 2), mid (2-5), far (5+), and for steps apart: near (1-2 segments), mid (3-5), far (6-12).
Usage: diag_distdecode.py <env> <arm> ...   (DD_QUICK=1 for a short test)"""
import json, os, sys, time, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, arms = sys.argv[1], sys.argv[2:]; torch.manual_seed(0); QUICK = bool(int(os.environ.get("DD_QUICK", 0)))
SRC = {"ant": (("l1_train.pt", "visual_antmaze_medium_explore_stitch_train.h5"), ("l1_val.pt", "visual_antmaze_medium_stitch_val.h5")),
       "fourroom": (("fourroom_l1_train.pt", "fourroom_tp35_d1.h5"), ("fourroom_l1_val.pt", "fourroom_tp35_d1_val.h5"))}[env]
NW = 12; NC = 6                                                                                    # window of 12 length-2 segments; 6 variable-length segments
def load(cache_name, h5_name, n_win, seed):
    vc = Cache(f"{H}/l3cache/{cache_name}", "cpu"); f = h5py.File(f"{H}/{h5_name}", "r"); XY = f["xy"]; OFF = f["ep_offset"][:]; LEN = f["ep_len"][:]
    rng = np.random.default_rng(seed); need = 2 * NW + 2; eps = [e for e in vc.eps if vc.T2[e] >= need]; rng.shuffle(eps); eps = eps[:2500]
    it = []
    for e in eps:
        ks = np.arange(0, vc.T2[e] - need + 1, 2)
        for k in rng.choice(ks, min(2, len(ks)), replace=False): it.append((e, int(k), int(LEN[e] // vc.T2[e])))
    rng.shuffle(it); it = it[:n_win]
    xyw = lambda e, k, fs, offs: torch.as_tensor(XY[np.sort(OFF[e] + (k + offs) * fs)], dtype=torch.float32)
    return vc, it, xyw, rng
def rank(x): x = np.asarray(x, float); r = np.empty(len(x)); r[x.argsort(kind="mergesort")] = np.arange(len(x)); return r
def spear(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(a) > 5 else float("nan")
def ridge(Xtr, Ytr, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; X = torch.cat([(Xtr - mu) / sd, torch.ones(len(Xtr), 1)], 1)
    W = torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1]), X.T @ Ytr); return lambda Z: torch.cat([(Z - mu) / sd, torch.ones(len(Z), 1)], 1) @ W
def r2(P, T_): T_ = T_.reshape(len(T_), -1); P = P.reshape(len(P), -1); return float(1 - ((P - T_) ** 2).sum() / ((T_ - T_.mean(0)) ** 2).sum())
TR = load(*SRC[0], 400 if QUICK else 3000, 0); VA = load(*SRC[1], 200 if QUICK else 1200, 1)
out = f"{H}/results/diag/distdecode_{env}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    if arm in rep and not QUICK: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    t0 = time.time(); j = torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max); r = {"d_max": d_max}
    def windows(D, nseg, lens_fn):
        vc, it, xyw, rng = D; hs, lat, xys = [], [], []
        for c in range(0, len(it), 400):
            part = it[c:c + 400]; L = lens_fn(len(part), rng); span = int(L.sum(1).max()) + 2
            st = torch.as_tensor([vc.off[e] + k for e, k, _ in part], dtype=torch.long); e2, a2 = vc.span(st, span)
            with torch.no_grad(): h, _, la = segment_states_and_actions(j, e2, a2, L, d_max)
            cum = torch.cat([torch.zeros(len(part), 1, dtype=torch.long), L.cumsum(1)], 1)
            xys.append(torch.stack([xyw(e, k, fs, cum[i].numpy()) for i, (e, k, fs) in enumerate(part)])); hs.append(h.float()); lat.append(la.float())
        return torch.cat(hs), torch.cat(lat), torch.cat(xys)
    fixed = lambda n, rng: torch.full((n, NW), 2, dtype=torch.long)
    hT, aT, xT = windows(TR, NW, fixed); hV, aV, xV = windows(VA, NW, fixed)
    typ = float((xT[:, 1:] - xT[:, :-1]).norm(dim=-1).median()); r["typical_move_xy"] = typ
    # A. codes -> move distance, length-2 segments (all models)
    def code_probe(aT_, xT_, hT_, aV_, xV_, hV_, lenT=None, lenV=None):
        dT = (xT_[:, 1:] - xT_[:, :-1]); dV = (xV_[:, 1:] - xV_[:, :-1]); A = aT_.shape[-1]
        q = {"move_r2": r2(ridge(aT_.reshape(-1, A), dT.norm(dim=-1).reshape(-1, 1))(aV_.reshape(-1, A)), dV.norm(dim=-1).reshape(-1, 1)),
             "dxy_r2_with_state": r2(ridge(torch.cat([aT_, hT_[:, :-1]], -1).reshape(-1, A + hT_.shape[-1]), dT.reshape(-1, 2))(torch.cat([aV_, hV_[:, :-1]], -1).reshape(-1, A + hV_.shape[-1])), dV.reshape(-1, 2))}
        if lenT is not None:
            pl = ridge(aT_.reshape(-1, A), lenT.reshape(-1, 1).float())(aV_.reshape(-1, A)).round().clamp(1, 3)
            q["len_acc"] = float((pl.view(-1) == lenV.reshape(-1).float()).float().mean()); q["move_by_len"] = {int(l): float(dV.norm(dim=-1)[lenV == l].median()) for l in (1, 2, 3)}
        return q
    r["code_len2"] = code_probe(aT, xT, hT, aV, xV, hV)
    if d_max >= 3:
        def windows_l(D):
            vc, it, xyw, rng = D; hs, lat, xys, ls = [], [], [], []
            for c in range(0, len(it), 400):
                part = it[c:c + 400]; L = torch.as_tensor(rng.integers(1, 4, (len(part), NC)), dtype=torch.long)
                st = torch.as_tensor([vc.off[e] + k for e, k, _ in part], dtype=torch.long); e2, a2 = vc.span(st, int(L.sum(1).max()) + 2)
                with torch.no_grad(): h, _, la = segment_states_and_actions(j, e2, a2, L, d_max)
                cum = torch.cat([torch.zeros(len(part), 1, dtype=torch.long), L.cumsum(1)], 1)
                xys.append(torch.stack([xyw(e, k, fs, cum[i].numpy()) for i, (e, k, fs) in enumerate(part)])); hs.append(h.float()); lat.append(la.float()); ls.append(L)
            return torch.cat(hs), torch.cat(lat), torch.cat(xys), torch.cat(ls)
        h3T, a3T, x3T, l3T = windows_l(TR); h3V, a3V, x3V, l3V = windows_l(VA)
        r["code_len123"] = code_probe(a3T, x3T, h3T, a3V, x3V, h3V, l3T, l3V)
    # B. state pairs -> distance
    def pairs(h, x, n_cross, g):
        n = len(h); i, jj = torch.triu_indices(NW + 1, NW + 1, 1); w = torch.arange(n).repeat_interleave(len(i))
        ia, ib = i.repeat(n), jj.repeat(n); A_, B_ = h[w, ia], h[w, ib]; xa, xb = x[w, ia], x[w, ib]; steps = (ib - ia).float()
        same = torch.ones(len(A_), dtype=torch.bool)
        u = torch.randint(0, n, (n_cross,), generator=g); v = torch.randint(0, n, (n_cross,), generator=g); ku = torch.randint(0, NW + 1, (n_cross,), generator=g); kv = torch.randint(0, NW + 1, (n_cross,), generator=g)
        keep = u != v; u, v, ku, kv = u[keep], v[keep], ku[keep], kv[keep]
        A_ = torch.cat([A_, h[u, ku]]); B_ = torch.cat([B_, h[v, kv]]); xa = torch.cat([xa, x[u, ku]]); xb = torch.cat([xb, x[v, kv]])
        steps = torch.cat([steps, torch.full((len(u),), float("nan"))]); same = torch.cat([same, torch.zeros(len(u), dtype=torch.bool)])
        return A_, B_, (xa - xb).norm(dim=-1) / typ, steps, same
    g = torch.Generator().manual_seed(0)
    AT, BT, dxT, sT, mT = pairs(hT, xT, 200000 if not QUICK else 20000, g); AV, BV, dxV, sV, mV = pairs(hV, xV, 60000 if not QUICK else 8000, g)
    feat = lambda a, b: torch.cat([a, b, a - b], -1)
    mlp = torch.nn.Sequential(torch.nn.Linear(3 * AT.shape[-1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 2))
    FT = feat(AT, BT); mu, sd = FT.mean(0), FT.std(0) + 1e-6; yT = torch.stack([torch.log1p(dxT), torch.nan_to_num(torch.log1p(sT), nan=0.0)], 1)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    for it_ in range(300 if QUICK else 3000):
        bi = torch.randint(0, len(FT), (4096,), generator=g); p = mlp((FT[bi] - mu) / sd)
        loss = ((p[:, 0] - yT[bi, 0]) ** 2).mean() + (((p[:, 1] - yT[bi, 1]) ** 2) * mT[bi].float()).sum() / mT[bi].float().sum().clamp_min(1)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): pV = mlp((feat(AV, BV) - mu) / sd)
    own = ((AV - BV) ** 2).sum(-1)
    B = {}
    for name, lo, hi in (("near", 0, 2), ("mid", 2, 5), ("far", 5, 1e9), ("all", 0, 1e9)):
        mk = (dxV >= lo) & (dxV < hi)
        B["xy_" + name] = {"n": int(mk.sum()), "own": spear(own[mk], dxV[mk]), "probe": spear(pV[mk, 0], dxV[mk])}
    for name, lo, hi in (("near", 1, 2), ("mid", 3, 5), ("far", 6, 12), ("all", 1, 12)):
        mk = mV & (sV >= lo) & (sV <= hi)
        B["steps_" + name] = {"n": int(mk.sum()), "own": spear(own[mk], sV[mk]), "probe": spear(pV[mk, 1], sV[mk])}
    r["pairs"] = B; r["sec"] = time.time() - t0; rep[arm] = r
    json.dump(rep, open(out if not QUICK else out.replace(".json", "_smoke.json"), "w"), indent=1)
    print("saved", arm, json.dumps({k: r[k] for k in ("code_len2", "code_len123") if k in r})[:500], "|", json.dumps(B)[:900], flush=True)
print("done", flush=True)
