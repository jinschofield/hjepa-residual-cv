"""Dec 6: WHY does a length-loss model's search start from bigger moves although the length input is held at 2?  CPU, nothing trained.
(diag_lenaxis.py of Nov 29 is the geometry read-out; this file is the causal test.)
Hypothesis H: the length head forces a "how far" part into the latent action; near the queue mean the direction cancels but "how far" stays
near the middle length, so the predictor imagines near-full-size moves there.
Length subspace P = span of the differences of the CLASS MEANS of TRAINING latent actions (mu_2 - mu_1, mu_3 - mu_2; Nov 29 showed the two
differences are not parallel, so one axis is not enough).  Nothing is fitted on validation or evaluation trajectories.
Sizes are in units of the median true length-2 step on validation windows (the unit of diag_lenmech.py).  ell = scalar coordinate along mu_3 - mu_1
in class units (class 1 -> 1, class 3 -> 3).
D0 (validation windows, true latent action of a length-L segment, length input HELD AT 2): real_L, imag_fd2_L, imag_own_L (own length input),
   head_acc_L (the model's own length head on (state, latent action)), ncm_acc_L (nearest training class mean), ell_L.
D1 step_mu_L: imagined move at the training class mean of length L; step_queue_mean; ell_queue_mean; dprime (class separation along mu_3 - mu_1).
T1 the planner's search (as diag_lenmech.py) with the STARTS shifted inside P so that their mean sits at the class-L mean's position in P
   (sL1, sL2, sL3), and by the same displacements copied into a random subspace orthogonal to P (rL1, rL3).  base = no shift.
T2 the same search with the P-coordinates of EVERY latent action clamped (projection inside the rollout) to the class-1 position (c1), the
   class-3 position (c3), the queue mean's own position (cq), and a random subspace clamped at the queue mean's position plus the c1 displacement (cr).
Every search reports start_step, found_step, start_left, left, arrive, ell of the starts and of the found plan, and the read-out of the first
starting latent action by the head and by the nearest class mean (shares read as each length): proof that the shift happened.
usage: diag_lenaxis2.py ENV TAG ARM [ARM ...]    LM_QUICK=1"""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0); QUICK = bool(int(os.environ.get("LM_QUICK", 0)))
S = 8 if QUICK else 32; STEPS = 40 if QUICK else 90; LR = 0.1; MIN_ITS, PATIENCE, REL = 30, 5, 1e-2; KT = {"ant": 9, "fourroom": 12}[env]; K = 8
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt'}.get(env, env + '_l1_val.pt') }", "cpu"); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
tc = Cache(f"{H}/l3cache/{ {'ant': 'l1_train.pt'}.get(env, env + '_l1_train.pt') }", "cpu")
out = f"{H}/results/diag/lenaxis2_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(torch.as_tensor(v).float().nanmedian()); nrm = lambda x: x.norm(dim=-1); rnd = lambda v: round(float(v), 4)
def stop_point(best):
    n = best.shape[1]; ref = torch.full((n,), float("inf")); stalled = torch.zeros(n, dtype=torch.long); stop = torch.full((n,), best.shape[0], dtype=torch.long); done = torch.zeros(n, dtype=torch.bool)
    for t in range(best.shape[0]):
        imp = ((ref - best[t]) > REL * ref.abs().clamp_min(1e-12)) | ~torch.isfinite(ref)
        ref = torch.where(imp & ~done, best[t], ref); stalled = torch.where(imp, torch.zeros_like(stalled), stalled + 1)
        s_ = (~done) & (t + 1 >= MIN_ITS) & (stalled >= PATIENCE); stop[s_] = t + 1; done |= s_
    return stop
for arm in arms:
    if rep.get(arm, {}).get("complete"): continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); d_min = int(j.seg_d_min); fact = bool(getattr(j, "factored", False))
        for p in m.parameters(): p.requires_grad_(False)
        Ls = list(range(d_min, d_max + 1))
        if os.environ.get("LA_LENS"): Ls = [int(x) for x in os.environ["LA_LENS"].split(",") if int(x) <= d_max]      # reference arms outside their training range (say so)
        Lmin, Lmax = Ls[0], Ls[-1]; de = {L: j.dur_embed(torch.full((1, 1, 1), float(L) / d_max)).float() for L in Ls}; de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
        has_head = hasattr(j, "dur_head")
        def rollout(h_, a_, dd_=None):
            hs, cur = [], h_; dd_ = de2 if dd_ is None else dd_
            for k in range(a_.shape[1]):
                e_ = j.predict(cur[:, None], j.action_embed(a_[:, k][:, None]).float() + dd_)[:, 0]
                cur = e_ if not fact else j.factored_combine(cur[:, None], a_[:, k][:, None], torch.full((cur.shape[0], 1), 2.0), e_[:, None])[:, 0]
                hs.append(cur)
            return torch.stack(hs, 1)
        size = lambda z_, a_, dd_=None: nrm(rollout(z_, a_[:, None], dd_)[:, 0] - z_)
        # unit: exactly as diag_lenmech.py
        starts, lens = table_items(vt, vc, 1 + K * 2, n_segments=K); idx = torch.randperm(starts.numel(), generator=torch.Generator().manual_seed(0))[:60 if QUICK else 400]
        emb, act = vc.span(starts[idx], 1 + K * 2)
        with torch.no_grad(): hW, _, aW = segment_states_and_actions(j, emb, act, lens[idx], d_max)
        hW, aW = hW.float(), aW.float(); A = aW.shape[-1]; st = float(nrm(hW[:, 1:] - hW[:, :-1]).median())
        q = getattr(j, "latent_action_queue", None); q = q.detach().float().reshape(-1, A) if (torch.is_tensor(q) and q.numel() > 0) else aW.reshape(-1, A)
        qm, qs, lo, hi = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
        # class means of TRAINING latent actions (the same training windows cut at every length)
        g0 = torch.Generator().manual_seed(0); eps = [tc.eps[i] for i in torch.randperm(len(tc.eps), generator=g0)[: 40 if QUICK else 400].tolist()]
        t1 = BoundaryTable.fixed({e: tc.T2[e] for e in eps}, 1); Kc = 4; ts, _ = table_items(t1, tc, 1 + Kc * d_max, n_segments=Kc)
        ti = torch.randperm(ts.numel(), generator=g0)[: 300 if QUICK else 3000]; temb, tact = tc.span(ts[ti], 1 + Kc * d_max); mu, cls = {}, {}
        with torch.no_grad():
            for L in Ls:
                _, _, aL = segment_states_and_actions(j, temb, tact, torch.full((ti.numel(), Kc), L, dtype=torch.long), d_max); cls[L] = aL.float().reshape(-1, A); mu[L] = cls[L].mean(0)
        v = mu[Lmax] - mu[Lmin]; gap = float(nrm(v)); u = v / gap
        ell = lambda a_: Lmin + (Lmax - Lmin) * ((a_ - mu[Lmin]) @ u) / gap                     # scalar coordinate in class units
        Bm = torch.linalg.qr(torch.stack([mu[Ls[i + 1]] - mu[Ls[i]] for i in range(len(Ls) - 1)], 1))[0].T.contiguous()      # (k, A) orthonormal basis of the length subspace P
        kP = Bm.shape[0]; G = torch.randn(A, kP, generator=torch.Generator().manual_seed(7)); G = G - Bm.T @ (Bm @ G); Rm = torch.linalg.qr(G)[0].T.contiguous()   # random subspace orthogonal to P
        MU = torch.stack([mu[L] for L in Ls]); LT = torch.tensor(Ls); ncm = lambda a_: LT[torch.cdist(a_.reshape(-1, A), MU).argmin(1)].view(a_.shape[:-1])
        head = (lambda h_, a_: j.dur_head(torch.cat([h_, j.action_embed(a_[:, None]).float()[:, 0]], -1)).argmax(-1) + d_min) if has_head else None
        share = lambda pred: {str(L): rnd((pred == L).float().mean()) for L in Ls}
        sd = (0.5 * (((cls[Lmin] - mu[Lmin]) @ u).var() + ((cls[Lmax] - mu[Lmax]) @ u).var())).sqrt()
        r = {"env": env, "step_true": st, "queue_n": int(len(q)), "lengths": Ls, "has_head": bool(has_head), "gap_rms_std": rnd((v / qs).pow(2).mean().sqrt()), "dprime": rnd(gap / float(sd)),
             "ell_mu": {str(L): rnd(ell(mu[L])) for L in Ls}, "ell_queue_mean": rnd(ell(qm)), "ell_queue_sd": rnd(ell(q).std()), "queue_ncm_share": share(ncm(q)),
             "cos_12_23": rnd(torch.nn.functional.cosine_similarity(mu[Ls[1]] - mu[Ls[0]], mu[Ls[-1]] - mu[Ls[-2]], dim=0)) if len(Ls) > 2 else None}
        # D0 / D1 on validation windows (measurement only)
        v1 = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 1); Kv = 2; vs, _ = table_items(v1, vc, 1 + Kv * d_max, n_segments=Kv)
        vi = torch.randperm(vs.numel(), generator=torch.Generator().manual_seed(0))[: 60 if QUICK else 400]; vemb, vact = vc.span(vs[vi], 1 + Kv * d_max); D0 = {}
        with torch.no_grad():
            for L in Ls:
                hL, _, aL = segment_states_and_actions(j, vemb, vact, torch.full((vi.numel(), Kv), L, dtype=torch.long), d_max); hL, aL = hL.float(), aL.float(); z, a = hL[:, 0], aL[:, 0]
                D0[str(L)] = {"real": rnd(md(nrm(hL[:, 1] - z)) / st), "imag_fd2": rnd(md(size(z, a)) / st), "imag_own": rnd(md(size(z, a, de[L])) / st), "ell": rnd(md(ell(a))),
                              "ncm_acc": rnd((ncm(a) == L).float().mean()), "head_acc": (rnd((head(z, a) == L).float().mean()) if has_head else None),
                              "step_mu": rnd(md(size(z, mu[L].expand_as(a))) / st)}
            r["step_queue_mean"] = rnd(md(size(z, qm.expand_as(a))) / st)
        r["D0"] = D0; print(arm, "D", json.dumps({k: r[k] for k in r if k != "env"}), flush=True)
        if os.environ.get("LA_D0ONLY"):
            r["seg_d_min"], r["seg_d_max"], r["force_dur"] = d_min, d_max, str(getattr(j, "force_dur", None)); ck2 = f"{H}/ckpts/{env}/{arm}_fd2/seed42/{arm}_fd2_object.ckpt"
            if os.path.exists(ck2): j2 = torch.load(ck2, map_location="cpu", weights_only=False).get_level(2); r["fd2_twin_force_dur"] = str(getattr(j2, "force_dur", None)); r["fd2_twin_has_head"] = hasattr(j2, "dur_head")
            rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print(arm, "D0ONLY", {k: r.get(k) for k in ("seg_d_min", "seg_d_max", "force_dur", "fd2_twin_force_dur", "fd2_twin_has_head")}, flush=True); continue
        # the planner's search on the evaluation tasks (start and goal states only; nothing fitted)
        ec = Cache(f"{H}/l3cache/evaltraj_{env}_l1.pt", "cpu"); tasks = sorted(ec.eps); tasks = tasks[:4] if QUICK else tasks; h0s, gs = [], []
        for e in tasks:
            T = ec.T2[e]; n = (T - 1) // 2; em, ac = ec.episode(e)
            with torch.no_grad(): h, _, _ = segment_states_and_actions(j, em[None, : 2 * n + 1], ac[None, : 2 * n + 1], torch.full((1, n), 2, dtype=torch.long), d_max)
            h0s.append(h[0, 0].float()); gs.append(h[0, -1].float())
        h0, g_ = torch.stack(h0s), torch.stack(gs); nb = h0.shape[0]; d0 = ((h0 - g_) ** 2).sum(-1).clamp_min(1e-9)
        hh, gg, dd = h0.repeat_interleave(S, 0), g_.repeat_interleave(S, 0), d0.repeat_interleave(S, 0)
        def search(shift=None, clamp=None):
            """shift: (A,) added to every starting latent action.  clamp: (basis (k, A), target coordinates (k,)) applied to every latent action inside the rollout."""
            gen = torch.Generator().manual_seed(1000); noise = torch.randn(nb, S, KT, A, generator=gen) * qs; noise[:, 0] = 0
            a0_ = qm.view(1, 1, 1, -1) + noise + (0 if shift is None else shift.view(1, 1, 1, -1))
            a = a0_.clamp(lo, hi).reshape(nb * S, KT, A).requires_grad_(True); opt = torch.optim.AdamW([a], lr=LR); best = torch.zeros(STEPS, nb); o = {}; snaps = {}
            eff = (lambda x: x) if clamp is None else (lambda x: x + (clamp[1] - x @ clamp[0].T) @ clamp[0])
            steps_of = lambda W: nrm(torch.cat([hh[:, None], W], 1).diff(dim=1)) / st
            for step in range(STEPS):
                ae = eff(a); W = rollout(hh, ae); cp = ((W[:, -1] - gg) ** 2).sum(-1) / dd
                opt.zero_grad(); cp.sum().backward(); bi = cp.detach().view(nb, S).argmin(1); best[step] = cp.detach().view(nb, S)[torch.arange(nb), bi]
                snaps[step] = (steps_of(W.detach()).mean(1).view(nb, S)[torch.arange(nb), bi], best[step].clone(), ell(ae.detach()).mean(1).view(nb, S)[torch.arange(nb), bi])
                if step == 0:
                    with torch.no_grad():
                        a1 = ae.detach()[:, 0]; o["start_ell_all"] = rnd(ell(ae.detach()).mean()); o["start_ncm"] = share(ncm(a1)); o["start_head"] = share(head(hh, a1)) if has_head else None
                        o["start_step_all"] = rnd(md(steps_of(W.detach()).mean(1)))
                opt.step()
                with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
            stop = stop_point(best); ar = torch.arange(nb); bs = torch.stack([snaps[t][1] for t in range(STEPS)]); ss = torch.stack([snaps[t][0] for t in range(STEPS)]); es = torch.stack([snaps[t][2] for t in range(STEPS)]); si = (stop - 1).clamp(0, STEPS - 1)
            o.update(start_left=rnd(md(bs[0].sqrt())), start_step=rnd(md(ss[0])), start_ell=rnd(md(es[0])), left=rnd(md(bs[si, ar].sqrt())), found_step=rnd(md(ss[si, ar])), found_ell=rnd(md(es[si, ar])),
                     arrive=rnd((bs[si, ar].sqrt() < 0.3).float().mean()), stop_it=rnd(md(stop.float())), left_end=rnd(md(bs[-1].sqrt())), step_end=rnd(md(ss[-1])), arrive_end=rnd((bs[-1].sqrt() < 0.3).float().mean()))
            return o
        cP = {L: (mu[L] - qm) @ Bm.T for L in Ls}; sh = {L: cP[L] @ Bm for L in Ls}; r["shift_rms_std"] = {"sL%d" % L: rnd((sh[L] / qs).pow(2).mean().sqrt()) for L in Ls}
        conds = [("base", None, None)] + [("sL%d" % L, sh[L], None) for L in Ls] + [("rL%d" % Lmin, cP[Lmin] @ Rm, None), ("rL%d" % Lmax, cP[Lmax] @ Rm, None),
                 ("c%d" % Lmin, None, (Bm, mu[Lmin] @ Bm.T)), ("c%d" % Lmax, None, (Bm, mu[Lmax] @ Bm.T)), ("cq", None, (Bm, qm @ Bm.T)), ("cr", None, (Rm, qm @ Rm.T + cP[Lmin]))]
        r["T"] = {}
        for nm, s_, c_ in conds:
            r["T"][nm] = search(s_, c_); print(arm, nm, json.dumps(r["T"][nm]), flush=True)
            rep[arm] = r; json.dump(rep, open(out, "w"), indent=1)
        r["complete"] = True; rep[arm] = r; json.dump(rep, open(out, "w"), indent=1)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-1800:], flush=True)
        if QUICK: raise
print("done", flush=True)
