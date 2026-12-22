"""Dec 22: inverse model of the ACID baseline (acid.py).  usage: fit_acid_idm.py ENV ARM [ARM ...]
G(z_t, z_{t+1}) -> a_t on REAL consecutive top-level states of the TRAINING cache: z = the arm's level-2 encoder at the boundaries of real
length-2 segments, a = the arm's latent macro-action of the real segment.  10 % of the windows are held out (no window is in both parts).
Saves ckpts/ENV/ARM/seed42/acid_idm.pt with the weights, the standardization statistics and the errors.
Also reports the residual on the arm's own IMAGINED next state for real (state, action) pairs of the held-out part (the level of c_a on real data)."""
import os, sys, math, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
import acid
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; arms = sys.argv[2:]; torch.manual_seed(0); HELD = 2; NSEG = 3
CACHE = {"ant": "l1_train.pt", "pusht": "pusht_l1_train.pt", "cube": "cube_l1_train.pt", "fourroom": "fourroom_l1_train.pt", "scene": "scene_l1_train.pt"}[env]
vc = Cache(f"{H}/l3cache/{CACHE}", "cpu")
tab = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {HELD: 1.0}, 123); starts, _ = table_items(tab, vc, NSEG * HELD + 2)
pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(60000, starts.numel()), replace=False))
STEPS, BATCH = 20000, 256
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    j = torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max); hs, ns, as_, ps = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(pick), 4096):
            e2, a2 = vc.span(starts[pick[i:i + 4096]], NSEG * HELD + 2)
            h, c, lat = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), HELD, dtype=torch.long), d_max)        # h (B, 4, D), lat (B, 3, A)
            hs.append(h[:, :-1].float()); ns.append(h[:, 1:].float()); as_.append(lat.float())
            p = j.predict(h[:, :1].float(), c[:, :1].float())[:, 0]                                                                    # the arm's imagined next state for the first real segment
            if bool(getattr(j, "factored", False)): p = j.factored_combine(h[:, :1].float(), lat[:, :1].float(), torch.full((h.shape[0], 1), float(HELD)), p[:, None])[:, 0]
            ps.append(p.float())
    h0, h1, a, p0 = torch.cat(hs), torch.cat(ns), torch.cat(as_), torch.cat(ps)                                                       # (N, 3, D) (N, 3, D) (N, 3, A) (N, D)
    N = h0.shape[0]; perm = torch.randperm(N); ntr = int(0.9 * N); tr, te = perm[:ntr], perm[ntr:]                                     # split by WINDOW
    flat = lambda x, idx: x[idx].reshape(-1, x.shape[-1])
    Htr, Ntr, Atr = flat(h0, tr), flat(h1, tr), flat(a, tr); Hte, Nte, Ate = flat(h0, te), flat(h1, te), flat(a, te)
    st = {"mu_h": Htr.mean(0), "sd_h": Htr.std(0) + 1e-6, "mu_d": (Ntr - Htr).mean(0), "sd_d": (Ntr - Htr).std(0) + 1e-6, "mu_a": Atr.mean(0), "sd_a": Atr.std(0) + 1e-6}
    X, Y = acid.features(Htr, Ntr, st), (Atr - st["mu_a"]) / st["sd_a"]; Xte, Yte = acid.features(Hte, Nte, st), (Ate - st["mu_a"]) / st["sd_a"]
    g = acid.make_mlp(X.shape[-1], Y.shape[-1]); opt = torch.optim.AdamW(g.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
    for it in range(STEPS):
        idx = torch.randint(0, X.shape[0], (BATCH,)); loss = ((g(X[idx]) - Y[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 5000 == 0: print(f"  {env}/{arm} step {it} loss {float(loss):.4f}", flush=True)
    with torch.no_grad():
        e_tr = float(((g(X[:200000]) - Y[:200000]) ** 2).mean()); per = ((g(Xte) - Yte) ** 2).mean(0); e_te = float(per.mean())
        # residual on the arm's own imagined next state, real (state, action) pairs of the held-out windows (first segment of each window)
        e_im = float(((g(acid.features(h0[te, 0], p0[te], st)) - (a[te, 0] - st["mu_a"]) / st["sd_a"]) ** 2).mean())
        e_re = float(((g(acid.features(h0[te, 0], h1[te, 0], st)) - (a[te, 0] - st["mu_a"]) / st["sd_a"]) ** 2).mean())
    o = f"{H}/ckpts/{env}/{arm}/seed42/acid_idm.pt"
    torch.save({"g": g.state_dict(), "in": X.shape[-1], "out": Y.shape[-1], **st, "fit_err": e_tr, "heldout_err": e_te, "heldout_err_per_dim": per.tolist(),
                "resid_imagined_real_actions": e_im, "resid_real_first_segment": e_re, "n_windows": N, "n_fit": int(X.shape[0]), "n_heldout": int(Xte.shape[0]), "steps": STEPS, "cache": CACHE}, o)
    print(f"ACIDFIT {env}/{arm}: windows {N} | transitions fit {X.shape[0]} held-out {Xte.shape[0]} | state dim {h0.shape[-1]} action dim {a.shape[-1]} | fit error {e_tr:.4f} | held-out error {e_te:.4f} "
          f"(1.0 = predicting the mean; per dimension {[round(float(v), 3) for v in per]}) | residual on imagined next states for real actions {e_im:.4f} (real next states, same pairs: {e_re:.4f}) -> {o}", flush=True)
