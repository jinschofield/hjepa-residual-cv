"""Dec 10: how badly do representations and dynamics collapse as you go up the hierarchy?  CPU only, frozen checkpoints, nothing trained.
Prediction filed first: collapse_prediction_dec10.md.  Per level and model:
  A  states:   participation ratio and entropy rank of the covariance spectrum; ridge probe R2 of the task state (fit 80% / score 20% of
               episodes); distinctness = ||s(t+1) - s(t)|| (one level-1 step; one level-2 step in the three-level chain) / median random-pair distance.
  B  dynamics: (i) progress kept: <step(s + d, a) - step(s, a), d> / <d, d>, d = t (g - s), g a far real state, t = 0.1, 0.25;
               (ii) Jacobians: data-scaled ratio sqrt(tr(Js Ss Js^T) / tr(Ja Sa Ja^T)) (S = data covariance), state gain
               sqrt(tr(Js Ss Js^T) / tr(Ss)) (1 = a copy), median / top singular value of Js, ||Js||_F, ||Ja||_F (24 states, autograd);
               (iii) R2 of the predictor's output (and of the true next state) from the action alone and from (state, action): ridge and a small MLP.
  C  off-data: ||step(s, m + k (a - m)) - s|| / median true step, k = 1, 2, 4.
Parts:  l1 ENV..: level 1 from pixels (plain = level 1 of <pre>l2o_fixed2, residual = <env>_lewm_resid), raw normalised action blocks, history 1.
        up ENV..: level 2 (<pre>l2o_fixed2 / <pre>l2o_fact_fixed2_resid, seeds 42/43/44) from the level-1 cache, and levels 2 and 3 of
                  <pre>l3_fixed2 from its level-2 cache.  Push-T uses the TRAINING split everywhere (its validation set has 21 episodes).
usage: collapse_dec10.py PART ENV [ENV ...]      CQUICK=1: smoke run (small N, one seed), separate output file."""
import json, os, sys, time, glob, numpy as np, torch, h5py
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from train_l3 import Cache
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8))); torch.manual_seed(0)
H = os.environ["HJEPA_HOME"]; QUICK = bool(int(os.environ.get("CQUICK", 0))); PART = sys.argv[1]; ENVS = sys.argv[2:]
N = 300 if QUICK else 3000; NJ = 4 if QUICK else 24; MLP_STEPS = 60 if QUICK else 600
PRE = {"ant": "", "fourroom": "fourroom_", "pusht": "pusht_", "cube": "cube_", "scene": "scene_"}
SEEDS = ("",) if QUICK else ("", "_ts43", "_ts44")
H5 = {"ant": "visual_antmaze_medium_stitch_val.h5", "fourroom": "fourroom_tp35_d1_val.h5", "pusht": "pusht_expert_train.h5", "cube": "cube_single_expert_val.h5", "scene": "visual_scene_play_val.h5"}
L1C = {"ant": "l1_val.pt", "fourroom": "fourroom_l1_val.pt", "pusht": "pusht_l1_train.pt", "cube": "cube_l1_val.pt", "scene": "scene_l1_val.pt"}
L2C = {"ant": "val.pt", "fourroom": "fourroom_l2_val.pt", "pusht": "pusht_train.pt", "cube": "cube_l2_val.pt"}
md = lambda v: float(torch.as_tensor(v).float().nanmedian()); nrm = lambda x: x.norm(dim=-1)


def labels_of(env, idx):
    """Task state at h5 rows idx: xy (FourRoom, AntMaze), block xy + orientation (Push-T), block position + cos/sin yaw (Cube)."""
    f = h5py.File(f"{H}/{H5[env]}", "r"); idx = np.asarray(idx); o = np.argsort(idx); inv = np.argsort(o); u = idx[o]
    get = lambda k: np.asarray(f[k][u.tolist()] if len(np.unique(u)) == len(u) else np.stack([f[k][int(i)] for i in u]))[inv].reshape(len(idx), -1)
    if env in ("ant", "fourroom"): Y = get("xy")
    elif env == "pusht": Y = np.concatenate([get("state")[:, 2:4], get("block_ori")], 1)
    elif env == "cube" and os.environ.get("CUBE_LABEL") == "eff": Y = get("proprio_effector_pos")                      # sanity: the arm, which the camera surely sees
    elif env == "cube": yaw = get("privileged_block_0_yaw"); Y = np.concatenate([get("privileged_block_0_pos"), np.cos(yaw), np.sin(yaw)], 1)   # yaw, not the quaternion (sign ambiguity; first run gave R2 -0.1)
    else: return None
    return torch.as_tensor(Y, dtype=torch.float32)


def h5_rows(env, eps, frames):
    f = h5py.File(f"{H}/{H5[env]}", "r"); OFF = f["ep_offset"][:]; return np.array([int(OFF[e]) + int(t) for e, t in zip(eps, frames)]), f["ep_len"][:]


def spectrum(X):
    X = X.double() - X.double().mean(0); ev = torch.linalg.eigvalsh(X.T @ X / (len(X) - 1)).clamp_min(0).flip(0); p = ev / ev.sum()
    return {"pr": float(ev.sum() ** 2 / (ev ** 2).sum()), "erank": float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())), "dim": int(X.shape[1]), "top1_share": float(p[0])}


def split(ep):
    ue = np.unique(ep); hold = set(np.random.default_rng(2).permutation(ue)[: max(1, len(ue) // 5)].tolist()); return torch.as_tensor(np.array([e not in hold for e in ep]))


def ridge_r2(X, Y, fit, lam=10.0):
    X, Y = X.double(), Y.double(); mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, dtype=X.dtype)], 1)
    W = torch.linalg.solve(Xs[fit].T @ Xs[fit] + lam * torch.eye(Xs.shape[1], dtype=X.dtype), Xs[fit].T @ Y[fit]); P = Xs[~fit] @ W; T = Y[~fit]
    return float(1 - ((P - T) ** 2).sum() / ((T - T.mean(0)) ** 2).sum())


def mlp_r2(X, Y, fit, steps=MLP_STEPS):
    g = torch.Generator().manual_seed(0); mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6; ym, ys = Y[fit].mean(0), Y[fit].std(0) + 1e-6
    Xs, Ys = (X - mu) / sd, (Y - ym) / ys
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, Y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    with torch.enable_grad():
        for _ in range(steps):
            loss = ((net(Xs[fit]) - Ys[fit]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): P = net(Xs[~fit]) * ys + ym
    T = Y[~fit]; return float(1 - ((P - T) ** 2).sum() / ((T - T.mean(0)) ** 2).sum())


def run(step, S, A, chunk=1000):
    with torch.no_grad(): return torch.cat([step(S[c:c + chunk], A[c:c + chunk]).float() for c in range(0, len(S), chunk)])


def measure(step, S, S1, A, ep, Y, Pa, Pb, amean, box=None):
    """S, S1 (N, D) real states one step of this level apart; A (N, Da) the real action between them; ep (N,) episode ids; Y labels or None;
    Pa, Pb (M, D) real states one finest step apart (distinctness); amean (Da,) the action mean used for off-data scaling."""
    n = len(S); r = {"n": n}; fit = split(ep); r["n_fit"], r["n_test"] = int(fit.sum()), int((~fit).sum())
    g = torch.Generator().manual_seed(0); i1, i2 = torch.randint(0, n, (2, 4 * n), generator=g); ok = i1 != i2; i1, i2 = i1[ok][:n], i2[ok][:n]
    pair = md(nrm(S[i1] - S[i2])); r["A"] = {"spec": spectrum(S), "distinct_finest": md(nrm(Pb - Pa)) / pair, "distinct_own": md(nrm(S1 - S)) / pair, "pair_med": pair,
                                             "state_norm": md(nrm(S)), "probe_r2": (ridge_r2(S, Y, fit) if Y is not None else None)}
    if Y is not None: r["A"]["probe_r2_mlp"] = mlp_r2(S, Y, fit)
    P = run(step, S, A); st = md(nrm(S1 - S)); r["sanity"] = {"true_step": st, "rel_err": md(nrm(P - S1)) / st, "cos_change": float(torch.nn.functional.cosine_similarity(P - S, S1 - S, dim=-1).mean()),
                                                              "pred_step_over_true": md(nrm(P - S)) / st}
    perm = torch.roll(torch.arange(n), n // 2); gS = S[perm]; B = {}
    for t in (0.1, 0.25):
        d = t * (gS - S); o = run(step, S + d, A); B[f"keep_{t}"] = md(((o - P) * d).sum(-1) / (d * d).sum(-1)); B[f"size_{t}"] = md(nrm(o - P) / nrm(d))
    us, ua = (S[i1] - S[i2]) / 2 ** 0.5, (A[i1] - A[i2]) / 2 ** 0.5; e = 0.05                                                     # finite differences, data-shaped directions
    ds_, da_ = (run(step, S + e * us, A) - P) / e, (run(step, S, A + e * ua) - P) / e
    B["fd_state_resp"], B["fd_action_resp"] = md(nrm(ds_)), md(nrm(da_)); B["fd_ratio"] = B["fd_state_resp"] / max(B["fd_action_resp"], 1e-12)
    B["fd_state_gain"] = md(nrm(ds_) / nrm(us)); B["fd_state_gain_minus_id"] = md(nrm(ds_ - us) / nrm(us)); B["fd_ratio_minus_id"] = md(nrm(ds_ - us)) / max(B["fd_action_resp"], 1e-12)
    Ss, Sa = torch.cov(S.T.double()).float(), torch.cov(A.T.double()).float().reshape(A.shape[1], A.shape[1]); J = []
    for i in range(min(NJ, n)):
        try: Js, Ja = torch.autograd.functional.jacobian(lambda s_, a_: step(s_[None], a_[None])[0].float(), (S[i].clone(), A[i].clone()), vectorize=True)
        except Exception: Js, Ja = torch.autograd.functional.jacobian(lambda s_, a_: step(s_[None], a_[None])[0].float(), (S[i].clone(), A[i].clone()))
        I = torch.eye(Js.shape[0]); sv = torch.linalg.svdvals(Js); trs, tra, tr0 = float(((Js @ Ss) * Js).sum()), float(((Ja @ Sa) * Ja).sum()), float(((( Js - I) @ Ss) * (Js - I)).sum())
        J.append({"sv_med": float(sv.median()), "sv_max": float(sv[0]), "fro_s": float(Js.norm()), "fro_a": float(Ja.norm()), "ratio_data": (trs / max(tra, 1e-20)) ** 0.5,
                  "gain_data": (trs / float(torch.trace(Ss))) ** 0.5, "ratio_data_minus_id": (tr0 / max(tra, 1e-20)) ** 0.5})
    for k in J[0]: B["jac_" + k] = float(np.median([x[k] for x in J]))
    B["jac_raw_ratio"] = B["jac_fro_s"] / max(B["jac_fro_a"], 1e-12)
    SA = torch.cat([S, A], 1)
    for nm, T in (("pred", P), ("true", S1), ("pred_change", P - S), ("true_change", S1 - S)):
        B[f"r2_a_{nm}"] = ridge_r2(A, T, fit); B[f"r2_sa_{nm}"] = ridge_r2(SA, T, fit); B[f"r2_s_{nm}"] = ridge_r2(S, T, fit)
    B["mlp_r2_a_pred"] = mlp_r2(A, P, fit); B["mlp_r2_sa_pred"] = mlp_r2(SA, P, fit); B["mlp_r2_s_pred"] = mlp_r2(S, P, fit)
    r["B"] = B; C = {}
    for k in (1.0, 2.0, 4.0):
        Ak = amean + k * (A - amean); C[f"move_{k:g}"] = md(nrm(run(step, S, Ak) - S)) / st
        if box is not None: C[f"beyond_box_{k:g}"] = float(((Ak < box[0]) | (Ak > box[1])).float().mean())
    r["C"] = C; return r


def say(key, r):
    B, A, C = r["B"], r["A"], r["C"]
    print("%-46s PR %5.1f/%d er %5.1f probe %s dist %.3f | sane err %.2f cos %.2f | keep %.2f %.2f | fdratio %.2f jacratio %.2f gain %.2f | R2a %.2f R2sa %.2f mlpA %.2f | C2 %.2f C4 %.2f" % (
        key, A["spec"]["pr"], A["spec"]["dim"], A["spec"]["erank"], "%.2f" % A["probe_r2"] if A["probe_r2"] is not None else "  - ", A["distinct_finest"], r["sanity"]["rel_err"], r["sanity"]["cos_change"],
        B["keep_0.1"], B["keep_0.25"], B["fd_ratio"], B["jac_ratio_data"], B["jac_gain_data"], B["r2_a_pred"], B["r2_sa_pred"], B["mlp_r2_a_pred"], C["move_2"], C["move_4"]), flush=True)


def load_obj(env, arm):
    d = f"{H}/ckpts/{env}/{arm}/seed42"; ck = f"{d}/{arm}_object.ckpt"
    if not os.path.exists(ck):
        eps_ = sorted(glob.glob(f"{d}/{arm}_epoch_*_object.ckpt"), key=lambda p: int(p.split("_epoch_")[1].split("_")[0]))
        if not eps_: return None, None
        ck = eps_[-1]
    m = torch.load(ck, map_location="cpu", weights_only=False).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m, os.path.basename(ck)


def seg_step(j):
    d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False)); de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
    def step(h, z):
        e_ = j.predict(h[:, None], j.action_embed(z[:, None]).float() + de2)[:, 0]
        return e_ if not fact else j.factored_combine(h[:, None], z[:, None], torch.full((h.shape[0], 1), 2.0), e_[:, None])[:, 0]
    return step, fact


OUT = lambda env: f"/scratch/js16012/tmp/bypass/collapse_dec10_{env}_{PART}{'_quick' if QUICK else ''}{os.environ.get('CTAG', '')}.json"
for env in ENVS:
    t0 = time.time(); rep = json.load(open(OUT(env))) if os.path.exists(OUT(env)) else {}
    def save(key, r):
        rep[key] = r; json.dump(rep, open(OUT(env), "w"), indent=1); say(f"{env}/{key}", r)
    if PART == "l1":
        from l3_cache import load_train_config, build_datasets
        import main_hjepa as M
        cfg = load_train_config(f"{H}/ckpts/{env}/{env}_lewm_resid/seed42/config.yaml"); train, val = build_datasets(cfg, H); ds = train if env == "pusht" else val
        fs = int(ds.level1["frameskip"]); span = 2 * fs; rng = np.random.default_rng(0)
        eps = np.array([e for e in sorted({ep for ep, _ in ds.clip_indices}) if int(ds.lengths[e]) >= span])
        pe = rng.choice(eps, N, replace=True); ps = np.array([rng.integers(0, int(ds.lengths[e]) - span + 1) for e in pe])
        rows, LEN = h5_rows(env, pe, ps); lab_ok = all(int(LEN[e]) == int(ds.lengths[e]) for e in np.unique(pe)); Y = labels_of(env, rows) if lab_ok else None
        print(f"{env} l1: split {'train' if env == 'pusht' else 'val'}, frameskip {fs}, {len(np.unique(pe))} episodes, labels {'ok' if Y is not None else 'NONE'} (h5 lengths match {lab_ok})", flush=True)
        items = ds.load_chunk(pe, ps, ps + span)
        batch = {k: torch.stack([torch.as_tensor(it[k]) for it in items]) for k in ("pixels", "proprio", "action") if k in items[0]}
        batch["action"] = batch["action"].reshape(N, 2, -1).float(); M._normalize_uint8_images_on_device(batch); Araw = batch["action"][:, 0]
        box = (Araw.quantile(0.02, 0), Araw.quantile(0.98, 0)); amean = Araw.mean(0)
        for name, arm in (("plain", f"{PRE[env]}l2o_fixed2"), ("resid", f"{env}_lewm_resid")):
            if f"L1/{name}" in rep: continue
            m, ckname = load_obj(env, arm)
            if m is None: print("skip", arm, flush=True); continue
            j = m.get_level(1); fact = bool(getattr(j, "factored", False)); onemb = bool(getattr(j, "factored_on_embed", False))
            with torch.no_grad(): emb = torch.cat([j.encode({k: v[i:i + 50] for k, v in batch.items()})["embed_0"].float() for i in range(0, N, 50)])
            def step(h, a, j=j, fact=fact, onemb=onemb):
                ae = j.action_embed(a[:, None]); p = j.predict(h[:, None], ae)[:, -1]
                if fact and onemb: p = j.factored_combine(h[:, None], ae, torch.ones(h.shape[0], 1), p[:, None])[:, 0]
                elif fact: raise RuntimeError("factored level 1 not on the embedding")
                return p
            with torch.no_grad():                                                                          # wiring check against the planner's own path
                k_ = 16; ref = j.rollout({"pixels": torch.zeros(k_, 1, 1), "embed_0": emb[:k_, :1][:, None]}, Araw[:k_, None, None], history_size=1)["predicted_embed_0"][:, 0, -1].float()
                wire = float((ref - step(emb[:k_, 0], Araw[:k_])).abs().max())
            S, S1 = emb[:, 0], emb[:, 1]
            r = measure(step, S, S1, Araw, pe, Y, S, S1, amean, box); r.update({"arm": arm, "ckpt": ckname, "factored": fact, "on_embed": onemb, "wiring_maxdiff": wire, "level": 1, "chain": "seg"})
            save(f"L1/{name}", r)
    elif PART == "up":
        vc = Cache(f"{H}/l3cache/{L1C[env]}", "cpu"); it = [(e, k) for e in vc.eps for k in range(0, vc.T2[e] - 2, 2)]; rng = np.random.default_rng(0)
        sel = rng.choice(len(it), min(N, len(it)), replace=False); it = [it[i] for i in sel]
        st = torch.as_tensor([vc.off[e] + k for e, k in it]); ep = np.array([e for e, _ in it])
        f_ = h5py.File(f"{H}/{H5[env]}", "r"); LEN = f_["ep_len"][:]; fs = {e: int(LEN[e]) // vc.T2[e] for e in set(ep.tolist())}
        rows, _ = h5_rows(env, ep, [k * fs[e] for e, k in it]); Y = labels_of(env, rows)
        emb3, act3 = vc.span(st, 3)
        print(f"{env} up: level-1 cache {L1C[env]}, {len(it)} items from {len(set(ep.tolist()))} episodes, level-1 frames per step {sorted(set(fs.values()))[:3]}", flush=True)
        for name, a0 in (("plain", "l2o_fixed2"), ("resid", "l2o_fact_fixed2_resid")):
            for s in SEEDS:
                if env == "scene" and s: continue
                key = f"L2/{name}/{s or '_ts42'}"; arm = PRE[env] + a0 + s
                if key in rep: continue
                m, ckname = load_obj(env, arm)
                if m is None: print("skip", arm, flush=True); continue
                j = m.get_level(2); d_max = int(j.seg_d_max); step, fact = seg_step(j)
                with torch.no_grad():
                    h, _, lat = segment_states_and_actions(j, emb3, act3, torch.full((len(st), 1), 2, dtype=torch.long), d_max)
                    h1, _, _ = segment_states_and_actions(j, emb3[:, :2], act3[:, :2], torch.full((len(st), 1), 1, dtype=torch.long), d_max)
                S, S1, Z = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float(); q = getattr(j, "latent_action_queue", None)
                amean = q.detach().float().reshape(-1, Z.shape[1]).mean(0) if (torch.is_tensor(q) and q.numel() > 0) else Z.mean(0)
                r = measure(step, S, S1, Z, ep, Y, h1[:, 0].float(), h1[:, 1].float(), amean); r.update({"arm": arm, "ckpt": ckname, "factored": fact, "level": 2, "chain": "seg", "mode": getattr(j, "factored_mode", None)})
                save(key, r); del m
        if env in L2C:                                                                                    # the three-level model, plain only
            arm = f"{PRE[env]}l3_fixed2"; m, ckname = load_obj(env, arm)
            if m is None: print("skip", arm, flush=True)
            else:
                v2 = Cache(f"{H}/l3cache/{L2C[env]}", "cpu"); it2 = [(e, k) for e in v2.eps for k in range(0, v2.T2[e] - 2, 2)]
                sel = np.random.default_rng(0).choice(len(it2), min(N, len(it2)), replace=False); it2 = [it2[i] for i in sel]
                st2 = torch.as_tensor([v2.off[e] + k for e, k in it2]); ep2 = np.array([e for e, _ in it2]); fs2 = {e: int(LEN[e]) // v2.T2[e] for e in set(ep2.tolist())}
                assert max(v2.eps) < len(LEN), (L2C[env], max(v2.eps), len(LEN))
                rows2, _ = h5_rows(env, ep2, [k * fs2[e] for e, k in it2]); Y2 = labels_of(env, rows2); e2, a2 = v2.span(st2, 3)
                print(f"{env} three-level: level-2 cache {L2C[env]}, {len(it2)} items, {len(set(ep2.tolist()))} episodes, level-1 frames per level-2 step {sorted(set(fs2.values()))[:3]}", flush=True)
                j2 = m.get_level(2)
                if "L2T/plain" not in rep:
                    step2 = lambda h_, a_: j2.predict(h_[:, None], a_[:, None])[:, 0]
                    with torch.no_grad(): h3 = j2.predict(e2[:, :3], a2[:, :3])[:, 1].float()                                # history-2 prediction, for the wiring check only
                    r = measure(step2, e2[:, 0], e2[:, 1], a2[:, 0], ep2, Y2, e2[:, 0], e2[:, 1], a2[:, 0].mean(0))
                    r.update({"arm": arm, "ckpt": ckname, "level": 2, "chain": "three", "hist2_rel_err": md(nrm(h3 - e2[:, 2])) / md(nrm(e2[:, 2] - e2[:, 1])), "note": "action = cached level-2 action embedding"})
                    save("L2T/plain", r)
                if "L3T/plain" not in rep:
                    j3 = m.get_level(3); d3 = int(j3.seg_d_max); step3, fact3 = seg_step(j3)
                    with torch.no_grad():
                        h, _, lat = segment_states_and_actions(j3, e2, a2, torch.full((len(st2), 1), 2, dtype=torch.long), d3)
                        h1, _, _ = segment_states_and_actions(j3, e2[:, :2], a2[:, :2], torch.full((len(st2), 1), 1, dtype=torch.long), d3)
                    S, S1, Z = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float(); q = getattr(j3, "latent_action_queue", None)
                    amean = q.detach().float().reshape(-1, Z.shape[1]).mean(0) if (torch.is_tensor(q) and q.numel() > 0) else Z.mean(0)
                    r = measure(step3, S, S1, Z, ep2, Y2, h1[:, 0].float(), h1[:, 1].float(), amean); r.update({"arm": arm, "ckpt": ckname, "factored": fact3, "level": 3, "chain": "three"})
                    save("L3T/plain", r)
    print(f"{env} {PART} done in {time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
