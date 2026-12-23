"""Dec 22: copy of forward_share_truth_dec10.py with ONE change: the median and the mean leave out the pairs whose two start states are equal
(their share is 0/0, which made the stored Push-T median NaN).  The pooled slope is unchanged.  Output: forward_share_truth_dec22_nz_<env>.json.
usage: forward_share_truth_dec22_nz.py ENV [ENV ...]"""
import json, os, sys, numpy as np, torch, h5py
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa"); sys.path.insert(0, "/scratch/js16012/tmp/bypass")
from train_l3 import Cache
from models.jepa import segment_states_and_actions
torch.set_num_threads(16); torch.set_grad_enabled(False)
H = os.environ["HJEPA_HOME"]
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_"}
H5 = {"ant": "visual_antmaze_medium_stitch_val.h5", "fourroom": "fourroom_tp35_d1_val.h5", "pusht": "pusht_expert_train.h5", "cube": "cube_single_expert_val.h5"}
L1C = {"ant": "l1_val.pt", "fourroom": "fourroom_l1_val.pt", "pusht": "pusht_l1_train.pt", "cube": "cube_l1_val.pt"}
NMAX = 30000
def lab(env, rows):
    f = h5py.File(f"{H}/{H5[env]}", "r", swmr=True); o = np.argsort(rows); inv = np.argsort(o); g = lambda k: np.asarray(f[k][rows[o].tolist()]).reshape(len(rows), -1)[inv]
    return {"ant": lambda: g("xy"), "fourroom": lambda: g("xy"), "pusht": lambda: g("state")[:, 2:4], "cube": lambda: g("privileged_block_0_pos")}[env]().astype(np.float64)
def share(dE, dS):
    num = (dE * dS).sum(-1); den = (dS * dS).sum(-1); ok = den > 1e-12; r = num[ok] / den[ok]   # 22 Dec: a pair with two equal start states has den = 0 and no share; it is left out and counted
    return {"median": float(np.median(r)), "pooled": float(num.sum() / den.sum()), "mean": float(np.mean(r)), "n_used": int(ok.sum()), "n_zero_start_difference": int((~ok).sum())}
for env in sys.argv[1:]:
    out = f"/scratch/js16012/tmp/bypass/forward_share_truth_dec22_nz_{env}.json"; rep = {}
    vc = Cache(f"{H}/l3cache/{L1C[env]}", "cpu"); it = [(e, k) for e in vc.eps for k in range(0, vc.T2[e] - 2)]
    rng = np.random.default_rng(0); it = [it[i] for i in sorted(rng.choice(len(it), min(NMAX, len(it)), replace=False))]
    st = torch.as_tensor([vc.off[e] + k for e, k in it]); ep = np.array([e for e, _ in it]); E3, A3 = vc.span(st, 3)
    f = h5py.File(f"{H}/{H5[env]}", "r", swmr=True); OFF, LEN = f["ep_offset"][:], f["ep_len"][:]; fs = np.array([int(LEN[e]) // vc.T2[e] for e in ep]); kk = np.array([k for _, k in it])
    X0 = lab(env, OFF[ep] + kk * fs); X1 = lab(env, OFF[ep] + (kk + 2) * fs)
    for name, a0 in (("plain", "l2o_fixed2"), ("resid", "l2o_fact_fixed2_resid")):
        for s in ("", "_ts43", "_ts44"):
            arm = PRE[env] + a0 + s; ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
            if not os.path.exists(ck): print("skip", arm); continue
            j = torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
            h, _, lat = segment_states_and_actions(j, E3, A3, torch.full((len(st), 1), 2, dtype=torch.long), d_max); S, Eend, Z = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float()
            de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
            def step(hh, zz):
                o = []
                for c in range(0, len(hh), 2000):
                    a, b = hh[c:c + 2000], zz[c:c + 2000]; e_ = j.predict(a[:, None], j.action_embed(b[:, None]).float() + de2)[:, 0]
                    o.append(e_ if not fact else j.factored_combine(a[:, None], b[:, None], torch.full((a.shape[0], 1), 2.0), e_[:, None])[:, 0])
                return torch.cat(o).float()
            P = step(S, Z); n = len(S); g = torch.Generator().manual_seed(0); r1, r2 = torch.randint(0, n, (2, 200000), generator=g)
            zq, sq = float((Z[r1] - Z[r2]).norm(dim=-1).quantile(0.05)), float((S[r1] - S[r2]).norm(dim=-1).quantile(0.10))
            Ep = torch.as_tensor(ep); I, J = [], []
            for c in range(0, n, 2000):                                                     # nearest neighbour in z among other episodes
                D = torch.cdist(Z[c:c + 2000], Z); D[Ep[c:c + 2000, None] == Ep[None]] = float("inf"); dmin, jj = D.min(1)
                ii = torch.arange(c, c + len(jj)); ok = (dmin < zq) & ((S[ii] - S[jj]).norm(dim=-1) < sq); I.append(ii[ok]); J.append(jj[ok])
            I, J = torch.cat(I), torch.cat(J)
            dS, dE, dP = (S[I] - S[J]).numpy(), (Eend[I] - Eend[J]).numpy(), (P[I] - P[J]).numpy()
            dSx, dEx = X0[I.numpy()] - X0[J.numpy()], X1[I.numpy()] - X1[J.numpy()]; okx = (dSx ** 2).sum(-1) > 1e-8
            Ic, Jc = [], []                                                                 # control: start-matched, z not matched
            for c in range(0, n, 2000):
                D = torch.cdist(S[c:c + 2000], S); D[Ep[c:c + 2000, None] == Ep[None]] = float("inf"); dmin, jj = D.min(1); ii = torch.arange(c, c + len(jj)); ok = dmin < sq; Ic.append(ii[ok]); Jc.append(jj[ok])
            Ic, Jc = torch.cat(Ic), torch.cat(Jc)
            r = {"arm": arm, "n_items": n, "n_pairs": int(len(I)), "z_thr": zq, "s_thr": sq, "real_latent": share(dE, dS), "model_latent": share(dP, dS),
                 "real_xy": share(dEx[okx], dSx[okx]) if okx.sum() > 10 else None, "n_pairs_xy": int(okx.sum()),
                 "start_dist_over_step": float(np.median(np.linalg.norm(dS, axis=1)) / float((Eend - S).norm(dim=-1).median())),
                 "control_real_latent": share((Eend[Ic] - Eend[Jc]).numpy(), (S[Ic] - S[Jc]).numpy()), "control_model_latent": share((P[Ic] - P[Jc]).numpy(), (S[Ic] - S[Jc]).numpy()), "n_control": int(len(Ic))}
            rep[f"{name}/{s or '_ts42'}"] = r; json.dump(rep, open(out, "w"), indent=1)
            print(f"{env} {name}{s}: n {r['n_pairs']} | REAL latent {r['real_latent']['median']:.2f} (pooled {r['real_latent']['pooled']:.2f}) xy {r['real_xy']['median'] if r['real_xy'] else float('nan'):.2f} | MODEL same pairs {r['model_latent']['median']:.2f} | control real {r['control_real_latent']['median']:.2f} model {r['control_model_latent']['median']:.2f} (n {r['n_control']}) | start/step {r['start_dist_over_step']:.2f}", flush=True)
print("done", flush=True)
