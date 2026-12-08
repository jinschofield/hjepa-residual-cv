"""Dec 5: fit the position read-out used by the planner's POSCOST term.  CPU only.
A ridge map (lambda 10, on standardised level-2 states) from the top-level state to the agent's xy, fitted on TRAINING episodes only
(80% of sampled training episodes fit, the other 20% report R2; the validation split is only scored, never fitted; evaluation trips
are not touched).  States: level-2 boundary states at length 2 from the cached level-1 stream, as the planner sees them.
Saves ckpts/<env>/<arm>/seed42/pos_probe.pt = {W (D+1, 2), mu (D), sd (D), r2_train_holdout, r2_val, n_fit}.
Usage: fit_posprobe.py <env> <arm> [<arm> ...]"""
import os, sys, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, arms = sys.argv[1], sys.argv[2:]; torch.manual_seed(0); NSEG = 4
SRC = {"ant": (("l1_train.pt", "visual_antmaze_medium_explore_stitch_train.h5"), ("l1_val.pt", "visual_antmaze_medium_stitch_val.h5")),
       "fourroom": (("fourroom_l1_train.pt", "fourroom_tp35_d1.h5"), ("fourroom_l1_val.pt", "fourroom_tp35_d1_val.h5"))}[env]
def windows(cache_name, h5_name, n_cap, seed):
    vc = Cache(f"{H}/l3cache/{cache_name}", "cpu"); f = h5py.File(f"{H}/{h5_name}", "r"); XY = f["xy"]; OFF = f["ep_offset"][:]; LEN = f["ep_len"][:]
    assert max(vc.eps) < len(LEN), (cache_name, h5_name, max(vc.eps), len(LEN))
    rng = np.random.default_rng(seed); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[: min(len(eps), 2000)]
    it = []
    for e in eps:
        fs = LEN[e] // vc.T2[e]; assert fs >= 1 and abs(LEN[e] / vc.T2[e] - fs) < 1.0, (e, LEN[e], vc.T2[e])
        ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(2, len(ks)), replace=False): it.append((e, int(k), int(fs)))
    rng.shuffle(it); it = it[:n_cap]
    xy = torch.stack([torch.as_tensor(XY[np.sort(OFF[e] + (k + 2 * np.arange(NSEG + 1)) * fs)], dtype=torch.float32) for e, k, fs in it])
    st = torch.as_tensor([vc.off[e] + k for e, k, _ in it], dtype=torch.long); ep = torch.as_tensor([e for e, _, _ in it])
    return vc, st, xy, ep
tr = windows(*SRC[0], 4000, 0); va = windows(*SRC[1], 1500, 1)
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    j = torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max)
    def states(vc, st):
        hs = []
        with torch.no_grad():
            for c in range(0, len(st), 500):
                e2, a2 = vc.span(st[c:c + 500], 2 * NSEG + 2); h, _, _ = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max); hs.append(h.float())
        return torch.cat(hs)
    hT = states(tr[0], tr[1]); hV = states(va[0], va[1]); D = hT.shape[-1]
    ueps = torch.unique(tr[3]); g = torch.Generator().manual_seed(0); hold = set(ueps[torch.randperm(len(ueps), generator=g)[: len(ueps) // 5]].tolist())
    fit = torch.tensor([int(e) not in hold for e in tr[3].tolist()])
    X, Y = hT[fit].reshape(-1, D), tr[2][fit].reshape(-1, 2); mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1); W = torch.linalg.solve(Xs.T @ Xs + 10.0 * torch.eye(D + 1), Xs.T @ Y)
    pos = lambda h: torch.cat([(h - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ W
    r2 = lambda P, T_: float(1 - ((P - T_) ** 2).sum() / ((T_ - T_.reshape(-1, 2).mean(0)) ** 2).sum())
    out = {"W": W, "mu": mu, "sd": sd, "r2_train_holdout": r2(pos(hT[~fit]), tr[2][~fit]), "r2_val": r2(pos(hV), va[2]), "n_fit": int(len(X)), "env": env, "arm": arm, "fitted_on": SRC[0]}
    p = f"{H}/ckpts/{env}/{arm}/seed42/pos_probe.pt"; torch.save(out, p)
    print("saved", p, "r2 train-holdout %.4f val %.4f n_fit %d" % (out["r2_train_holdout"], out["r2_val"], out["n_fit"]), flush=True)
print("done", flush=True)
