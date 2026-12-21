"""Dec 9: latent-action transplant test.  CPU only, frozen checkpoints, nothing trained.  Prediction filed first: transplant_prediction_dec9.md.
H: in the plain level 2 (next = P(s, z)) the latent action z encodes an absolute destination; in the residual (next = s + P(s, z)) a change.
Pairs (A, B) of real length-2 level-2 segments from the validation cache (as diag_why.py), different episodes, same pairs for every model.
  p = step(s_B, z_A);  m = median ||s_end - s||
  d_dest = ||p - s_A_end|| / m;  d_move = ||p - (s_B + s_A_end - s_A)|| / m;  d_self = ||step(s_A, z_A) - s_A_end|| / m;  d_stay = ||p - s_B|| / m
  D = d_move / (d_dest + d_move) per pair, median over pairs; far = top half by ||s_A - s_B||, near = bottom half.
Probe: ridge (standardised z, lambda 10) z -> s_end, z -> s_end - s, z -> s on training-cache segments, 80/20 split by episode, R2 on the 20%.
FourRoom example (seed 42): true xy from the val h5, predictions decoded with a ridge position probe refitted here (fit_posprobe.py recipe, length-2
boundary states of training episodes; nothing written to ckpts/).
usage: transplant_dec9.py ENV [ENV ...]     TQUICK=1: small smoke run, separate output file."""
import json, os, sys, numpy as np, torch, h5py
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from train_l3 import Cache
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; QUICK = bool(int(os.environ.get("TQUICK", 0)))
N = 300 if QUICK else 3000; NP = 3000 if QUICK else 30000
OUT = "/scratch/js16012/tmp/bypass/transplant_dec9%s%s.json" % ("_quick" if QUICK else "", os.environ.get("TTAG", ""))
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_", "scene": "scene_"}
VAL = lambda e: f"{H}/l3cache/" + ("l1_val.pt" if e == "ant" else f"{e}_l1_val.pt")
TRN = lambda e: f"{H}/l3cache/" + ("l1_train.pt" if e == "ant" else f"{e}_l1_train.pt")
SEEDS = ("", "_ts43", "_ts44")
md = lambda v: float(torch.as_tensor(v).float().median()); nrm = lambda x: x.norm(dim=-1)

def items(vc):
    it = [(e, k) for e in vc.eps for k in range(0, vc.T2[e] - 2, 2)]
    return np.array([vc.off[e] + k for e, k in it]), np.array([e for e, _ in it]), np.array([k for _, k in it])

def encode(j, vc, starts):
    d_max = int(j.seg_d_max); S, E, Z = [], [], []
    with torch.no_grad():
        for c in range(0, len(starts), 1000):
            emb, act = vc.span(torch.as_tensor(starts[c:c + 1000], dtype=torch.long), 3)
            h, _, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 1), 2, dtype=torch.long), d_max)
            S.append(h[:, 0].float()); E.append(h[:, 1].float()); Z.append(lat[:, 0].float())
    return torch.cat(S), torch.cat(E), torch.cat(Z)

def make_step(j):
    d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False)); de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
    def step(h, z):
        out = []
        with torch.no_grad():
            for c in range(0, len(h), 1000):
                hh, zz = h[c:c + 1000], z[c:c + 1000]
                e = j.predict(hh[:, None], j.action_embed(zz[:, None]).float() + de2)[:, 0]
                out.append(e if not fact else j.factored_combine(hh[:, None], zz[:, None], torch.full((hh.shape[0], 1), 2.0), e[:, None])[:, 0])
        return torch.cat(out).float()
    return step, fact, getattr(j, "factored_mode", None)

def ridge(Xf, Yf, lam=10.0):
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6; Xs = torch.cat([(Xf - mu) / sd, torch.ones(len(Xf), 1)], 1)
    W = torch.linalg.solve(Xs.T @ Xs + lam * torch.eye(Xs.shape[1]), Xs.T @ Yf)
    return lambda X: torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1) @ W

def r2(P, Y): return float(1 - ((P - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())

def load(env, arm):
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): return None
    return torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2)

rep = json.load(open(OUT)) if os.path.exists(OUT) else {}
for env in sys.argv[1:]:
    vc = Cache(VAL(env), "cpu"); st, ep, kk = items(vc); rng = np.random.default_rng(0)
    ia = rng.choice(len(st), min(N, len(st)), replace=False); ib = rng.integers(0, len(st), len(ia))
    multi = len(set(ep.tolist())) > 1
    for t in range(50):                                                                                   # B from a different episode (and a different segment)
        bad = (ep[ib] == ep[ia]) if multi else (ib == ia)
        if not bad.any(): break
        ib[bad] = rng.integers(0, len(st), int(bad.sum()))
    keep = ~((ep[ib] == ep[ia]) if multi else (ib == ia)); ia, ib = ia[keep], ib[keep]
    tc = Cache(TRN(env), "cpu"); tst, tep, tkk = items(tc); ip = np.random.default_rng(1).choice(len(tst), min(NP, len(tst)), replace=False)
    ueps = np.unique(tep[ip]); hold = set(np.random.default_rng(2).permutation(ueps)[: max(1, len(ueps) // 5)].tolist()); fitm = torch.as_tensor(np.array([e not in hold for e in tep[ip]]))
    arms = ["l2o_fixed2" + s for s in SEEDS] + ["l2o_fact_fixed2_resid" + s for s in SEEDS]
    ex = {} if env != "fourroom" else {"pairs": None}
    for a0 in arms:
        arm = PRE[env] + a0; key = f"{env}/{arm}"
        j = load(env, arm)
        if j is None: print("skip", key, flush=True); continue
        step, fact, mode = make_step(j)
        s, se, z = encode(j, vc, st); m = float(nrm(se - s).median())
        sA, sAe, zA, sB, sBe = s[ia], se[ia], z[ia], s[ib], se[ib]
        p = step(sB, zA); pself = step(sA, zA)
        dd = nrm(p - sAe) / m; dm = nrm(p - (sB + sAe - sA)) / m; ds = nrm(pself - sAe) / m; dst = nrm(p - sB) / m
        Dp = dm / (dd + dm).clamp_min(1e-9); dist = nrm(sA - sB); far = dist >= dist.median()
        def summ(mask): return {"n": int(mask.sum()), "D": md(Dp[mask]), "D_mean": float(Dp[mask].mean()), "d_dest": md(dd[mask]), "d_move": md(dm[mask]),
                                "d_self": md(ds[mask]), "d_stay": md(dst[mask]), "pair_dist": md(dist[mask]) / m}
        r = {"env": env, "arm": arm, "resid": "resid" in arm, "factored": fact, "mode": mode, "m": m, "n_pairs": int(len(ia)), "far": summ(far), "near": summ(~far), "all": summ(torch.ones_like(far))}
        ts, tse, tz = encode(j, tc, tst[ip])                                                              # probe on training-cache segments
        pr = {}
        for nm, Y in (("abs", tse), ("disp", tse - ts), ("start", ts)):
            f = ridge(tz[fitm], Y[fitm]); pr[nm] = r2(f(tz[~fitm]), Y[~fitm])
        r["probe_r2"] = pr; r["probe_n_fit"] = int(fitm.sum()); r["probe_n_test"] = int((~fitm).sum())
        if env == "fourroom" and a0 in ("l2o_fixed2", "l2o_fact_fixed2_resid"):                         # position probe + example data
            def xy_of(h5, cache, eps_, ks_):
                f = h5py.File(f"{H}/{h5}", "r"); XY = f["xy"]; OFF = f["ep_offset"][:]; LEN = f["ep_len"][:]
                return np.stack([XY[int(OFF[e] + k * (LEN[e] // cache.T2[e]))] for e, k in zip(eps_, ks_)]).astype(np.float32)
            txy0 = torch.as_tensor(xy_of("fourroom_tp35_d1.h5", tc, tep[ip], tkk[ip])); txy1 = torch.as_tensor(xy_of("fourroom_tp35_d1.h5", tc, tep[ip], tkk[ip] + 2))
            X = torch.cat([ts[fitm], tse[fitm]]); Y = torch.cat([txy0[fitm], txy1[fitm]]); pos = ridge(X, Y)
            vxy0 = torch.as_tensor(xy_of("fourroom_tp35_d1_val.h5", vc, ep, kk)); vxy1 = torch.as_tensor(xy_of("fourroom_tp35_d1_val.h5", vc, ep, kk + 2))
            r["posprobe_r2_train_holdout"] = r2(pos(torch.cat([ts[~fitm], tse[~fitm]])), torch.cat([txy0[~fitm], txy1[~fitm]]))
            r["posprobe_r2_val"] = r2(pos(torch.cat([s, se])), torch.cat([vxy0, vxy1]))
            if ex["pairs"] is None:                                                                       # example chosen by rule on the plain seed-42 run
                mv = nrm(vxy1[ia] - vxy0[ia]); dxy = nrm(vxy0[ia] - vxy0[ib]); cand = np.where((far & (mv >= mv.quantile(0.75)) & (dxy >= dxy.quantile(0.75))).numpy())[0]
                ex["pairs"] = {"chosen_index": int(cand[0]), "rule": "first far pair (plain seed 42) with A xy move >= q75 and A-B xy distance >= q75",
                               "candidates": cand[:50].tolist(), "true": {"A_start": vxy0[ia].tolist(), "A_end": vxy1[ia].tolist(), "B_start": vxy0[ib].tolist(), "B_end": vxy1[ib].tolist()}}
            nmk = "plain" if not r["resid"] else "resid"
            ex[nmk] = {"p_xy": pos(p).tolist(), "pself_xy": pos(pself).tolist(), "sA_xy_probe": pos(sA).tolist(), "sAe_xy_probe": pos(sAe).tolist(), "sB_xy_probe": pos(sB).tolist(),
                       "D": Dp.tolist(), "d_dest": dd.tolist(), "d_move": dm.tolist(), "far": far.tolist(), "posprobe_r2_val": r["posprobe_r2_val"]}
            if nmk == "plain":
                pp = f"{H}/ckpts/fourroom/{arm}/seed42/pos_probe.pt"
                if os.path.exists(pp):
                    q = torch.load(pp, map_location="cpu", weights_only=False); posx = lambda h_: torch.cat([(h_ - q["mu"]) / q["sd"], torch.ones(len(h_), 1)], 1) @ q["W"]
                    ex[nmk]["p_xy_existing_probe"] = posx(p).tolist()
        rep[key] = r; json.dump(rep, open(OUT, "w"), indent=1)
        print("%-40s m %.3f | far D %.2f (dest %.2f move %.2f stay %.2f) | near D %.2f | self %.2f | probe abs %.2f disp %.2f start %.2f" % (
            key, m, r["far"]["D"], r["far"]["d_dest"], r["far"]["d_move"], r["far"]["d_stay"], r["near"]["D"], r["all"]["d_self"], pr["abs"], pr["disp"], pr["start"]), flush=True)
    if env == "fourroom" and ex.get("pairs") is not None and "plain" in ex and "resid" in ex:
        i = ex["pairs"]["chosen_index"]; T = ex["pairs"]["true"]
        one = {"rule": ex["pairs"]["rule"], "pair_index": i, "candidates": ex["pairs"]["candidates"],
               "B_start_true": T["B_start"][i], "A_start_true": T["A_start"][i], "A_end_true": T["A_end"][i], "B_end_true": T["B_end"][i],
               "B_plus_A_move_true": (np.array(T["B_start"][i]) + np.array(T["A_end"][i]) - np.array(T["A_start"][i])).tolist(),
               "plain_pred": ex["plain"]["p_xy"][i], "resid_pred": ex["resid"]["p_xy"][i],
               "plain_self_pred": ex["plain"]["pself_xy"][i], "resid_self_pred": ex["resid"]["pself_xy"][i],
               "plain_pred_existing_probe": ex["plain"].get("p_xy_existing_probe", [None] * (i + 1))[i],
               "plain_D": ex["plain"]["D"][i], "resid_D": ex["resid"]["D"][i], "posprobe_r2_val": {"plain": ex["plain"]["posprobe_r2_val"], "resid": ex["resid"]["posprobe_r2_val"]},
               "note": "xy in the h5 'xy' units; *_true from the validation h5, *_pred decoded with a ridge position probe refitted per model on training episodes"}
        allp = {"far_pairs": [int(k) for k in np.where(np.array(ex["plain"]["far"]))[0][:300]], "true": T,
                "plain_pred": ex["plain"]["p_xy"], "resid_pred": ex["resid"]["p_xy"], "plain_D": ex["plain"]["D"], "resid_D": ex["resid"]["D"]}
        json.dump({"example": one, "all_pairs": allp}, open(OUT.replace(".json", "_fourroom_example.json"), "w"))
        print("example", json.dumps(one), flush=True)
print("done", flush=True)
