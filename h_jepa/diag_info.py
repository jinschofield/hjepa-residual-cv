"""Candidate information measures of a trained upper level, to be correlated with planning success across checkpoints (Nov 15, user request:
"look for info theory measures that would be correlated with success, across our runs").

Every measure is computed on windows of the held length d taken from an embedding cache: boundary states h_0..h_6 (seven states, six segments of
length d) and the segment conditionings c_0..c_5 with macro-action latents u_0..u_5, exactly as training builds them (segment_states_and_actions).
The level predicts z_3 from (h_0, h_1, h_2 ; c_0, c_1, c_2), then rolls z_4 and z_5 from its own predictions.  Gaussian estimates throughout:
MI between a target y and a prediction with residual e is 1/2 sum_i log(Var y_i / E e_i^2), per latent dimension.

Measures (all in nats unless noted):
  mi_pred1/2/3     predictive information of the model at 1, 2, 3 steps of its own rollout;  mi_full1 = the full-covariance version at 1 step
  nmse1/2/3        normalised squared error (1 - R^2) at 1, 2, 3 steps;  err_growth = nmse3 / nmse1
  mi_persist       predictive information of "stay where you are" (z_3 := h_2);  mi_gain = mi_pred1 - mi_persist
  mi_lin_state     held-out linear (ridge) prediction of h_3 from h_2;  mi_lin_sa: from [h_2, u_2];  lin_cmi = mi_lin_sa - mi_lin_state
  nonlin_surplus   mi_pred1 - mi_lin_sa: what the trained predictor adds over the best linear use of the same inputs
  cmi1             I(Z_3; A_2 | Z_2) by action swapping (the Nov 13 estimator);  cmi3: the same swap of c_2 read three steps later at z_5
  infonce1/3       InfoNCE lower bound on I(z^; h) with in-batch negatives, squared-distance critic at the residual scale;  retrieval1/3: top-1 retrieval accuracy
  mi_inv_true      how much of the macro-action u_2 a linear read-out recovers from the true pair (h_2, h_3);  mi_inv_pred: from (h_2, z_3);
                   inv_fidelity = mi_inv_pred / mi_inv_true (does the model move the way the action really moves the state?)
  mi_leftover      information about the residual r_1 that is still linearly available in h_2 (model misfit the predictor left on the table)
  eff_rank         participation ratio of the boundary-state covariance;  top1_share: its largest eigenvalue's share;  ent_state: 1/2 logdet
  eff_rank_resid   participation ratio of the one-step residual covariance
  disp_norm        mean ||h_3 - h_2|| (dynamics scale, a covariate rather than a measure)
Usage: diag_info.py <env> <run name or ckpt path> <cache .pt> <out prefix> [--level 2 --held 2 --K 8 --step d --max_windows 40000]"""
import sys, os, json, math, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from models.jepa import segment_states_and_actions

HIST, NROLL = 3, 3


def _gauss_mi(var_t, msq_e):
    return float(0.5 * torch.log(var_t.clamp_min(1e-10) / msq_e.clamp_min(1e-10)).sum())


def _ridge(X, Y, Xt, lam=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, device=X.device)], 1)
    Xts = torch.cat([(Xt - mu) / sd, torch.ones(len(Xt), 1, device=X.device)], 1)
    W = torch.linalg.solve(Xs.T @ Xs + lam * len(X) * torch.eye(Xs.shape[1], device=X.device), Xs.T @ Y); return Xts @ W


def _ridge_mi(X, Y, split):
    """held-out Gaussian MI of Y given a linear read-out of X (fit on split, scored on ~split), and the per-dimension R^2."""
    P = _ridge(X[split], Y[split], X[~split]); e = P - Y[~split]; yv = Y[~split].var(0); msq = (e ** 2).mean(0)
    r2 = (1 - msq / yv.clamp_min(1e-10)).clamp(0, 0.999); return _gauss_mi(yv, msq), r2


def _spectrum(Z):
    Zc = Z - Z.mean(0); C = Zc.T @ Zc / len(Z); lam = torch.linalg.eigvalsh(C.double()).clamp_min(0)
    return float(lam.sum() ** 2 / (lam ** 2).sum().clamp_min(1e-20)), float(lam.max() / lam.sum().clamp_min(1e-20)), float(0.5 * torch.log(lam + 1e-6 * lam.mean()).sum())


def _infonce(Z, Hh, tau, chunk=2048):
    """InfoNCE bound log B - CE with the critic -||z - h||^2 / (2 tau), tau = the total one-step residual energy (so the positive's logit is about -1/2),
    and the top-1 retrieval accuracy (is the true target the nearest state in the batch to the prediction?)."""
    tot, acc, n = 0.0, 0.0, 0; chunk = min(chunk, len(Z))
    for i in range(0, len(Z) - chunk + 1, chunk):
        z, h = Z[i : i + chunk], Hh[i : i + chunk]; D2 = torch.cdist(z, h) ** 2; logits = -D2 / (2 * tau); tgt = torch.arange(len(z), device=Z.device)
        ce = torch.nn.functional.cross_entropy(logits, tgt); tot += math.log(len(z)) - float(ce); acc += float((D2.argmin(1) == tgt).float().mean()); n += 1
    return tot / max(n, 1), acc / max(n, 1)


def _step(jepa, h, c, u, seg):
    """one prediction of the next boundary state from a context of three; factored arms add state + Delta(u, l) around the predicted eps as in training."""
    p = jepa.predict(h, c)
    if getattr(jepa, "factored", False): p = jepa.factored_combine(h, u, seg, p)
    return p[:, -1].float()


@torch.no_grad()
def measure(jepa, cache, d, K=8, step=None, max_windows=40000, batch=1024, seed=0):
    dev = cache.device; d_max = int(getattr(jepa, "seg_d_max", d)); span = (HIST + NROLL) * d + 1; step = step or d
    items = [(e, s) for e in cache.eps for s in range(0, cache.T2[e] - span + 1, step)]
    g = torch.Generator().manual_seed(seed); perm = torch.randperm(len(items), generator=g)[:max_windows]; items = [items[i] for i in perm]
    starts = torch.tensor([cache.off[e] + s for e, s in items], device=dev, dtype=torch.long)
    seg = torch.full((batch, HIST + NROLL), d, device=dev, dtype=torch.long); gd = torch.Generator(device=dev); gd.manual_seed(seed)
    H2, H3, H4, H5, Z3, Z4, Z5, U2, V1, V3 = ([] for _ in range(10))
    for i in range(0, len(starts), batch):
        st = starts[i : i + batch]; B = len(st); emb, act = cache.span(st, span)
        h, c, u = segment_states_and_actions(jepa, emb, act, seg[:B], d_max); h, c, u = h.float(), c.float(), u.float()
        sg = seg[:B]
        z3 = _step(jepa, h[:, :3], c[:, :3], u[:, :3], sg[:, :3])
        z4 = _step(jepa, torch.cat([h[:, 1:3], z3[:, None]], 1), c[:, 1:4], u[:, 1:4], sg[:, 1:4])
        z5 = _step(jepa, torch.cat([h[:, 2:3], z3[:, None], z4[:, None]], 1), c[:, 2:5], u[:, 2:5], sg[:, 2:5])
        p1, p3 = [z3], [z5]
        for k in range(K - 1):                                                   # swap the macro-action of segment 2 for another window's
            pm = torch.randperm(B, device=dev, generator=gd); c2 = c.clone(); c2[:, 2] = c[pm, 2]; u2 = u.clone(); u2[:, 2] = u[pm, 2]
            y3 = _step(jepa, h[:, :3], c2[:, :3], u2[:, :3], sg[:, :3]); p1.append(y3)
            y4 = _step(jepa, torch.cat([h[:, 1:3], y3[:, None]], 1), c2[:, 1:4], u2[:, 1:4], sg[:, 1:4])
            p3.append(_step(jepa, torch.cat([h[:, 2:3], y3[:, None], y4[:, None]], 1), c2[:, 2:5], u2[:, 2:5], sg[:, 2:5]))
        V1.append(torch.stack(p1).var(0, unbiased=False)); V3.append(torch.stack(p3).var(0, unbiased=False))
        H2.append(h[:, 2]); H3.append(h[:, 3]); H4.append(h[:, 4]); H5.append(h[:, 5]); Z3.append(z3); Z4.append(z4); Z5.append(z5); U2.append(u[:, 2])
    H2, H3, H4, H5, Z3, Z4, Z5, U2, V1, V3 = (torch.cat(x) for x in (H2, H3, H4, H5, Z3, Z4, Z5, U2, V1, V3))
    N = len(H2); out = {"n_windows": int(N), "held": int(d), "dim": int(H2.shape[1]), "macro_dim": int(U2.shape[1])}
    r1, r2, r3, pers = Z3 - H3, Z4 - H4, Z5 - H5, H2 - H3
    msq = lambda e: (e ** 2).mean(0)
    for k, (r, tgt) in enumerate(((r1, H3), (r2, H4), (r3, H5)), 1):
        out[f"mi_pred{k}"] = _gauss_mi(tgt.var(0), msq(r)); out[f"nmse{k}"] = float(msq(r).sum() / tgt.var(0).sum())
    out["err_growth"] = out["nmse3"] / max(out["nmse1"], 1e-10)
    out["mi_persist"] = _gauss_mi(H3.var(0), msq(pers)); out["mi_gain"] = out["mi_pred1"] - out["mi_persist"]
    try:
        Ct = torch.cov(H3.T.double()); Cr = (r1.T.double() @ r1.double()) / N; eps = 1e-3 * float(Ct.diagonal().mean()); I = torch.eye(len(Ct), device=dev, dtype=torch.double)
        out["mi_full1"] = float(0.5 * (torch.linalg.slogdet(Ct + eps * I)[1] - torch.linalg.slogdet(Cr + eps * I)[1]))
    except Exception as ex: out["mi_full1"] = float("nan"); out["mi_full1_err"] = repr(ex)
    split = torch.zeros(N, dtype=torch.bool, device=dev); split[: N // 2] = True
    out["mi_lin_state"], _ = _ridge_mi(H2, H3, split); out["mi_lin_sa"], _ = _ridge_mi(torch.cat([H2, U2], 1), H3, split)
    out["lin_cmi"] = out["mi_lin_sa"] - out["mi_lin_state"]; out["nonlin_surplus"] = out["mi_pred1"] - out["mi_lin_sa"]
    out["cmi1"] = float((0.5 * torch.log1p(V1 / msq(r1).clamp_min(1e-10)).sum(-1)).mean()); out["cmi3"] = float((0.5 * torch.log1p(V3 / msq(r3).clamp_min(1e-10)).sum(-1)).mean())
    out["effect1"] = float(V1.sum(-1).mean()); out["effect3"] = float(V3.sum(-1).mean())
    out["infonce1"], out["retrieval1"] = _infonce(Z3, H3, float(msq(r1).sum())); out["infonce3"], out["retrieval3"] = _infonce(Z5, H5, float(msq(r3).sum())); out["version"] = 3
    _, r2t = _ridge_mi(torch.cat([H2, H3], 1), U2, split); _, r2p = _ridge_mi(torch.cat([H2, Z3], 1), U2, split)
    out["mi_inv_true"] = float(-0.5 * torch.log1p(-r2t).sum()); out["mi_inv_pred"] = float(-0.5 * torch.log1p(-r2p).sum()); out["inv_fidelity"] = out["mi_inv_pred"] / max(out["mi_inv_true"], 1e-6)
    _, r2l = _ridge_mi(H2, r1, split); out["mi_leftover"] = float(-0.5 * torch.log1p(-r2l).sum())
    out["eff_rank"], out["top1_share"], out["ent_state"] = _spectrum(torch.cat([H2, H3])); out["eff_rank_resid"], out["top1_share_resid"], _ = _spectrum(r1)
    out["disp_norm"] = float((H3 - H2).norm(dim=-1).mean()); out["state_norm"] = float(H3.norm(dim=-1).mean())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("env"); ap.add_argument("run"); ap.add_argument("cache"); ap.add_argument("out")
    ap.add_argument("--level", type=int, default=2); ap.add_argument("--held", type=int, default=2); ap.add_argument("--K", type=int, default=8); ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--max_windows", type=int, default=40000); ap.add_argument("--device", default=None)
    a = ap.parse_args(); H = os.environ.get("HJEPA_HOME", "/scratch/js16012/hjepa_home"); dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = a.run if a.run.endswith(".ckpt") else f"{H}/ckpts/{a.env}/{a.run}/seed42/{a.run}_object.ckpt"
    m = torch.load(ck, map_location="cpu", weights_only=False).to(dev).eval(); jepa = m.get_level(a.level); cache = Cache(a.cache, dev)
    out = measure(jepa, cache, a.held, K=a.K, step=a.step, max_windows=a.max_windows); out.update(env=a.env, ckpt=ck, cache=a.cache, level=a.level)
    json.dump(out, open(a.out + ".json", "w"), indent=1); print(json.dumps(out))
