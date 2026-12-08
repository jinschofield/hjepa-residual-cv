"""Validation-set re-test of the Push-T offline probes (Oct 27 evening): the expert TRAIN set repeats configurations, so held-out train
episodes leak.  Fit everything on the train cache, test on the VAL cache (pusht_expert_val, 21 episodes): step 4 (u -> true 10-step change,
MLP R^2), step 5 (coherence of K u-clusters for the true agent displacement; two-segment composition), routing (next piece from state+goal).
usage: diag_valtest.py ENV ARM [ARM ...]  -> results/diag/valtest.json"""
import json, os, sys, numpy as np, torch, torch.nn as nn, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = os.environ.get("PL_DEV", "cpu"); env, arms = sys.argv[1], sys.argv[2:]; L = 2; FS = 5; KS = tuple(int(k) for k in os.environ.get("VT_KS", "8 16 32").split()); NTR = int(os.environ.get("VT_TRAIN_EPS", 2000))
CACHES = {"ant": ("l1_train.pt", "l1_val.pt"), "pusht": ("pusht_l1_train.pt", "pusht_l1_val.pt"), "cube": ("cube_l1_train.pt", "cube_l1_val.pt")}
H5S = {"ant": ("visual_antmaze_medium_explore_stitch_train.h5", "visual_antmaze_medium_stitch_val.h5"), "pusht": ("pusht_expert_train.h5", "pusht_expert_val.h5"), "cube": ("cube_single_expert_train.h5", "cube_single_expert_val.h5")}
cache = {"train": Cache(f"{H}/l3cache/{CACHES[env][0]}", dev), "val": Cache(f"{H}/l3cache/{CACHES[env][1]}", dev)}
h5s = {"train": h5py.File(f"{H}/{H5S[env][0]}", "r"), "val": h5py.File(f"{H}/{H5S[env][1]}", "r")}
def pos(h5): return torch.tensor(h5["xy"][:] if env == "ant" else (h5["proprio_effector_pos"][:] if env == "cube" else h5["state"][:][:, :2]), dtype=torch.float32)
def blockpos(h5): return torch.tensor(h5["state"][:][:, 2:4], dtype=torch.float32) if env == "pusht" else (torch.tensor(h5["privileged_block_0_pos"][:], dtype=torch.float32) if env == "cube" else None)
def collect(split, j, d_max, max_eps):
    c, h5 = cache[split], h5s[split]; P = pos(h5); Bp = blockpos(h5); ep_off, ep_len = h5["ep_offset"][:], h5["ep_len"][:]; recs = []
    for e in sorted(c.eps)[:max_eps]:
        T = c.T2[e]; n = (T - 1 - 3 * L) // L
        if n < 3: continue
        ks = np.arange(n) * L; ok = (ks + 2 * L) * FS < ep_len[e]; ks = ks[ok]; n = len(ks)
        if n < 3: continue
        starts = c.off[e] + torch.as_tensor(ks); emb, act = c.span(starts.to(dev), 1 + 3 * L)
        with torch.no_grad(): h, cc, u = segment_states_and_actions(j, emb, act, torch.full((n, 3), L, device=dev), d_max)
        t0 = ep_off[e] + ks * FS; t1 = t0 + L * FS; t2 = t0 + 2 * L * FS
        D1 = P[torch.as_tensor(t1)] - P[torch.as_tensor(t0)]; D2 = P[torch.as_tensor(t2)] - P[torch.as_tensor(t1)]
        rec = dict(h=h[:, 0].float().cpu(), u=u[:, 0].float().cpu(), u2=u[:, 1].float().cpu(), D1=D1, D2=D2, g=h[-1, 1].float().cpu())
        if Bp is not None: rec["B1"] = Bp[torch.as_tensor(t1)] - Bp[torch.as_tensor(t0)]
        recs.append(rec)
    return recs
def cat(recs, k): return torch.cat([r[k] for r in recs])
def kmeans(X, k, iters=60):
    g = torch.Generator().manual_seed(0); C = X[torch.randperm(len(X), generator=g)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        for i in range(k):
            if (a == i).any(): C[i] = X[a == i].mean(0)
    return C
def mlp_reg(X, Y, Xt, epochs=150):
    torch.manual_seed(0); mu, sd = X.mean(0), X.std(0) + 1e-6; ym, ys = Y.mean(0), Y.std(0) + 1e-6
    f = nn.Sequential(nn.Linear(X.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, Y.shape[1])); opt = torch.optim.Adam(f.parameters(), 1e-3); Xn, Yn = (X - mu) / sd, (Y - ym) / ys
    for ep in range(epochs):
        perm = torch.randperm(len(Xn))
        for i in range(0, len(Xn), 512): idx = perm[i:i + 512]; loss = ((f(Xn[idx]) - Yn[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return f((Xt - mu) / sd) * ys + ym
def mlp_clf(X, y, Xt, k, epochs=60):
    torch.manual_seed(0); mu, sd = X.mean(0), X.std(0) + 1e-6; f = nn.Sequential(nn.Linear(X.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, k)); opt = torch.optim.Adam(f.parameters(), 1e-3); Xn = (X - mu) / sd
    for ep in range(epochs):
        perm = torch.randperm(len(Xn))
        for i in range(0, len(Xn), 512): idx = perm[i:i + 512]; loss = nn.functional.cross_entropy(f(Xn[idx]), y[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return f((Xt - mu) / sd).argmax(1)
def r2(p, y): return float(1 - ((p - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
out = f"{H}/results/diag/valtest.json"
for arm in arms:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    TR, VA = collect("train", j, d_max, NTR), collect("val", j, d_max, 10 ** 9)
    Utr, Uva, Dtr, Dva, Htr, Hva = cat(TR, "u"), cat(VA, "u"), cat(TR, "D1"), cat(VA, "D1"), cat(TR, "h"), cat(VA, "h")
    res = {"env": env, "train_segments": int(len(Utr)), "val_segments": int(len(Uva)), "val_episodes": len(VA)}
    res["step4:d_agent_xy:u:mlp:val"] = r2(mlp_reg(Utr, Dtr, Uva), Dva); res["step4:d_agent_xy:h:mlp:val"] = r2(mlp_reg(Htr, Dtr, Hva), Dva); res["step4:d_agent_xy:hu:mlp:val"] = r2(mlp_reg(torch.cat([Htr, Utr], 1), Dtr, torch.cat([Hva, Uva], 1)), Dva)
    if env in ("pusht", "cube"): Btr, Bva = cat(TR, "B1"), cat(VA, "B1"); res["step4:d_block_xy:u:mlp:val"] = r2(mlp_reg(Utr, Btr, Uva), Bva); res["step4:d_block_xy:h:mlp:val"] = r2(mlp_reg(Htr, Btr, Hva), Bva)
    for K in KS:
        C = kmeans(Utr, K); ltr = torch.cdist(Utr, C).argmin(1); mu_D = torch.stack([Dtr[ltr == k].mean(0) if (ltr == k).any() else Dtr.mean(0) for k in range(K)])
        lva = torch.cdist(Uva, C).argmin(1); res[f"step5:k{K}:coh_u:val"] = r2(mu_D[lva], Dva)
        l2va = torch.cdist(cat(VA, "u2"), C).argmin(1); Ysum = Dva + cat(VA, "D2"); res[f"step5:k{K}:compose_r2:val"] = r2(mu_D[lva] + mu_D[l2va], Ysum); res[f"step5:k{K}:compose_first_only_r2:val"] = r2(2 * mu_D[lva], Ysum)
        # routing: next piece from [h_t, g] trained on train episodes, tested on val episodes
        Xtr = torch.cat([torch.cat([r_["h"][1:], r_["g"][None].expand(len(r_["h"]) - 1, -1)], 1) for r_ in TR]); ytr = torch.cat([torch.cdist(r_["u"], C).argmin(1)[1:] for r_ in TR])
        Xva = torch.cat([torch.cat([r_["h"][1:], r_["g"][None].expand(len(r_["h"]) - 1, -1)], 1) for r_ in VA]); yva = torch.cat([torch.cdist(r_["u"], C).argmin(1)[1:] for r_ in VA])
        pred = mlp_clf(Xtr, ytr, Xva, K); res[f"route:k{K}:state_goal:val"] = float((pred == yva).float().mean()); res[f"route:k{K}:chance:val"] = float(torch.bincount(ytr, minlength=K).max() / len(ytr))
        prev_tr = torch.cat([torch.cdist(r_["u"], C).argmin(1)[:-1] for r_ in TR]); prev_va = torch.cat([torch.cdist(r_["u"], C).argmin(1)[:-1] for r_ in VA]); Tm = torch.zeros(K, K); Tm.index_put_((prev_tr, ytr), torch.ones(len(ytr)), accumulate=True); res[f"route:k{K}:chain:val"] = float((Tm.argmax(1)[prev_va] == yva).float().mean())
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep.setdefault(f"{env}/{arm}", {}).update(res); json.dump(rep, open(out, "w"), indent=1); print(arm, {k: round(v, 3) for k, v in res.items() if isinstance(v, float)}, flush=True)
print("saved", out)
