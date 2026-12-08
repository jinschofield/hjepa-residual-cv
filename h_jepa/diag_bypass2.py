"""Which part of the bypass keeps the action alive, and does the dead direction carry information? CPU diagnostic (Nov 25).
usage: diag_bypass2.py ENV ARM_OR_LABEL=PATH [...]      (a bare arm name resolves to its final object checkpoint; ARM@K to its epoch-K checkpoint)
Per model, on true length-2 validation segments (h0, goal hg, true macro-action latent a*), latent coordinates scaled by their
1st-99th percentile range:
  jac_full / jac_eps / jac_delta   singular values of d step / d a at a*, of the predictor path alone, and of the state-free path alone
  lesion (factored only)           the model with Delta removed at inference: one-step error, singular values (already jac_eps)
  shuffle_k                        for each of the four right-singular directions v_k of the full Jacobian (k = 0 strongest .. 3 weakest):
                                   replace the component of a* along v_k by that of another segment; report the rise in one-step error
                                   relative to the unshuffled error, and the share of the latent's variance that lies along v_k
  true_info_k                      how much of the TRUE change hg - h0 the component of a* along v_k predicts on its own (ridge R2 on
                                   held-out segments), i.e. whether the data's action latent carries real information in a direction
                                   the model ignores
Merges into results/diag/bypass2.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; items = sys.argv[2:]; N = int(os.environ.get("BP_N", 256)); torch.manual_seed(0)
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", "cpu"); n_steps = {e: vc.T2[e] for e in vc.eps}
tab = BoundaryTable.random_lengths(n_steps, {2: 1.0}, 123); out = f"{H}/results/diag/bypass2.json"

def resolve(it):
    if "=" in it: return it.split("=", 1)
    if "@" in it: a, k = it.split("@"); return it, f"{H}/ckpts/{env}/{a}/seed42/{a}_epoch_{k}_object.ckpt"
    return it, f"{H}/ckpts/{env}/{it}/seed42/{it}_object.ckpt"

for it in items:
    label, ck = resolve(it)
    if not os.path.exists(ck): print("skip (no checkpoint)", label, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    for p in m.parameters(): p.requires_grad_(False)
    dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
    def eps_path(h, a): return j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur_emb)[:, 0]
    def delta_path(a): return j.action_effect(a[:, None], torch.full((a.shape[0], 1), 2.0))[:, 0]
    def step(h, a): return eps_path(h, a) if not fact else j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), eps_path(h, a)[:, None])[:, 0]
    starts, lens = table_items(tab, vc, 3 * 2 + 2); rng = np.random.default_rng(0); pick = torch.as_tensor(rng.choice(starts.numel(), min(4096, starts.numel()), replace=False))
    emb, act = vc.span(starts[pick], 3 * 2 + 2)
    with torch.no_grad():
        h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 3), 2, dtype=torch.long), d_max)
    H0, HG, A = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float(); lo, hi = A.quantile(0.01, 0), A.quantile(0.99, 0); rangev = (hi - lo).clamp_min(1e-6); D = A.shape[1]
    n = min(N, H0.shape[0]); h0, hg, a_star = H0[:n], HG[:n], A[:n]; base = ((h0 - hg) ** 2).sum(-1)
    r = {"env": env, "ckpt": ck, "factored": fact, "n": int(n), "mode": str(getattr(j, "factored_mode", "full")) if fact else "plain"}
    def svs(fn, k=48):
        S, V = [], []
        for s in range(min(k, n)):
            J = torch.autograd.functional.jacobian(fn(s), a_star[s]) * rangev[None]; _, Sv, Vh = torch.linalg.svd(J, full_matrices=False); S.append(Sv.numpy()); V.append(Vh)
        return np.array(S), V
    Sf, Vf = svs(lambda s: (lambda a: step(h0[s][None], a[None])[0])); r["jac_full"] = [float(x) for x in Sf.mean(0)]; r["jac_full_cond"] = float(np.median(Sf[:, 0] / np.maximum(Sf[:, -1], 1e-9)))
    if fact:
        Se, _ = svs(lambda s: (lambda a: eps_path(h0[s][None], a[None])[0])); r["jac_eps"] = [float(x) for x in Se.mean(0)]; r["jac_eps_cond"] = float(np.median(Se[:, 0] / np.maximum(Se[:, -1], 1e-9)))
        Sd, _ = svs(lambda s: (lambda a: delta_path(a[None])[0])); r["jac_delta"] = [float(x) for x in Sd.mean(0)]
    with torch.no_grad():
        pred = step(h0, a_star); e0 = ((pred - hg) ** 2).sum(-1); r["fit_rel"] = float((e0 / base).mean())
        if fact: r["fit_rel_without_delta"] = float(((((h0 + eps_path(h0, a_star)) - hg) ** 2).sum(-1) / base).mean())
        # direction-wise shuffle on the first 48 segments (their own singular directions), partners drawn from the pool
        K = min(48, n); perm = torch.as_tensor(rng.permutation(A.shape[0])[:K]); sh, vs, tinfo = [], [], []
        Asc = A / rangev; var_tot = float(Asc.var(0).sum())
        for k in range(D):
            rise, share = [], []
            for s in range(K):
                v = Vf[s][k]                                                           # unit vector in scaled latent coordinates
                a_sc = a_star[s] / rangev; b_sc = A[perm[s]] / rangev; a_new = (a_sc + (torch.dot(b_sc - a_sc, v)) * v) * rangev
                e1 = ((step(h0[s][None], a_new[None])[0] - hg[s]) ** 2).sum(); rise.append(float((e1 - e0[s]) / e0[s].clamp_min(1e-9))); share.append(float(((Asc - Asc.mean(0)) @ v).var() / var_tot))
            sh.append(float(np.median(rise))); vs.append(float(np.mean(share)))
        r["shuffle_error_rise"] = sh; r["latent_variance_share"] = vs
        # does the latent's component along a GLOBAL weak direction predict the true change? use the mean right-singular basis
        Vm = torch.stack(Vf).mean(0); Q, _ = torch.linalg.qr(Vm.T); Q = Q.T                                          # (D, D) orthonormal rows, strongest first (approximately)
        Y = (HG - H0); ntr = int(0.7 * Y.shape[0]); Ym = Y[:ntr].mean(0)
        for k in range(D):
            x = ((Asc - Asc.mean(0)) @ Q[k])[:, None]; X = torch.cat([x, x ** 2, torch.ones_like(x)], 1); W = torch.linalg.lstsq(X[:ntr], Y[:ntr]).solution
            tinfo.append(float(1 - ((Y[ntr:] - X[ntr:] @ W) ** 2).sum() / ((Y[ntr:] - Ym) ** 2).sum()))
        Xall = torch.cat([Asc - Asc.mean(0), (Asc - Asc.mean(0)) ** 2, torch.ones(Asc.shape[0], 1)], 1); W = torch.linalg.lstsq(Xall[:ntr], Y[:ntr]).solution
        r["true_change_r2_by_direction"] = tinfo; r["true_change_r2_all_directions"] = float(1 - ((Y[ntr:] - Xall[ntr:] @ W) ** 2).sum() / ((Y[ntr:] - Ym) ** 2).sum())
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{label}"] = r; json.dump(rep, open(out, "w"), indent=1)
    print(f"{env}/{label}", json.dumps(r), flush=True)
print("saved")
