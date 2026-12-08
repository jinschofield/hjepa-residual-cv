"""Dec 6: does the SIZE OF THE START NOISE explain why a length-loss model's search starts from bigger moves?  CPU, nothing trained.
Candidate C: the planner scales its start noise by the queue's per-dimension std; the length loss pulls the length classes apart, which inflates
that std; so the starts get larger kicks and the predictor answers with bigger imagined moves.
The planner's own recipe (stable_worldmodel/solver/gd.py, level 2: var_scale 1.0, action_clip_sigma unset): mean = queue.mean(0); std = queue.std(0,
unbiased=False).clamp_min(1e-4), per dimension; every plan position starts at the mean; sample 0 is the mean itself, every other sample adds
N(0, 1) * std * var_scale per dimension; the starts are NOT clipped; after every optimiser step each latent action is clipped per dimension to the
2% .. 98% quantiles of the queue.  (diag_lenmech.py clipped the starts as well; this file does not.)  Length input held at 2 everywhere.
Units: sizes in median true length-2 steps (validation windows).  Classes = TRAINING segments cut at each length the model was trained on
(plain: one class).  ws = within-class std per dimension (equal class weights).  "ws units" = RMS over dimensions of (x / ws).
N1 imagined move at queue mean + s * (planner's noise), s in 0, 0.25, 0.5, 1, 1.5, 2 (s = 1 is the planner's start); also with the length-2-only queue.
N2 queue variance (sum over dimensions): total, between-class and within-class parts (training sample); the length-2-only queue; the RMS size of one
   start-noise draw in ws units (noise_ws); distance from the queue mean to the nearest queue entry (queue-std and ws units).
N3 imagined move with only the part of the noise inside a 2-D subspace, only the rest, and both: length subspace P (span of class-mean
   differences; length-loss arms) and a random 2-D subspace (every arm).
N4 Jacobian (central finite differences, step 0.02 queue-std) of the imagined next state w.r.t. the latent action at the queue mean and at true latent actions: top singular value and Frobenius
   norm per absolute unit, per queue-std and per ws (all divided by the unit step).
CAUSAL (the search of diag_lenmech.py part B with the planner's start recipe: 32 starts, 50 tasks, same stop rule), start_step / found_step / arrive:
 length loss: base; C1 = start noise inside P shrunk to the within-class std along each P direction; C1r = the same factors applied to the rest of
   the noise (reference); C3a = mean and box from the full queue, noise std from the length-2-only queue; C3b = noise std from the full queue, mean
   and box from the length-2-only queue; q2 = mean, std and box all from the length-2-only queue.
 plain / control: base; C2 = noise multiplied so that noise_ws equals the reference length-loss arm's; x1.5; x2.
Every search prints the MEASURED rms of its start noise (ws units; total, inside P, rest): proof that the manipulation took effect.
usage: diag_startnoise.py ENV TAG ARM [REF_LENGTH_LOSS_ARM]    LM_QUICK=1    SN_PART=N|C|NC (default NC)"""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag, arm = sys.argv[1], sys.argv[2], sys.argv[3]; ref = sys.argv[4] if len(sys.argv) > 4 else None; torch.manual_seed(0)
QUICK = bool(int(os.environ.get("LM_QUICK", 0))); PART = os.environ.get("SN_PART", "NC")
S = 8 if QUICK else 32; STEPS = 40 if QUICK else 90; LR = 0.1; MIN_ITS, PATIENCE, REL = 30, 5, 1e-2; KT = {"ant": 9, "fourroom": 12}[env]; K = 8
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt'}.get(env, env + '_l1_val.pt') }", "cpu"); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
tc = Cache(f"{H}/l3cache/{ {'ant': 'l1_train.pt'}.get(env, env + '_l1_train.pt') }", "cpu")
out = f"{H}/results/diag/startnoise_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(torch.as_tensor(v).float().nanmedian()); nrm = lambda x: x.norm(dim=-1); rnd = lambda v: round(float(v), 4); rms = lambda x: float(x.pow(2).mean().sqrt())
def stop_point(best):
    n = best.shape[1]; ref_ = torch.full((n,), float("inf")); stalled = torch.zeros(n, dtype=torch.long); stop = torch.full((n,), best.shape[0], dtype=torch.long); done = torch.zeros(n, dtype=torch.bool)
    for t in range(best.shape[0]):
        imp = ((ref_ - best[t]) > REL * ref_.abs().clamp_min(1e-12)) | ~torch.isfinite(ref_)
        ref_ = torch.where(imp & ~done, best[t], ref_); stalled = torch.where(imp, torch.zeros_like(stalled), stalled + 1)
        s_ = (~done) & (t + 1 >= MIN_ITS) & (stalled >= PATIENCE); stop[s_] = t + 1; done |= s_
    return stop
g0 = torch.Generator().manual_seed(0); eps = [tc.eps[i] for i in torch.randperm(len(tc.eps), generator=g0)[: 40 if QUICK else 400].tolist()]
t1 = BoundaryTable.fixed({e: tc.T2[e] for e in eps}, 1); Kc = 4; ts_, _ = table_items(t1, tc, 1 + Kc * 3, n_segments=Kc); ti = torch.randperm(ts_.numel(), generator=g0)[: 300 if QUICK else 3000]; temb, tact = tc.span(ts_[ti], 1 + Kc * 3)
def geometry(arm_):
    """Model, queue statistics and class statistics (training windows cut at every length the model was trained on)."""
    m = torch.load(f"{H}/ckpts/{env}/{arm_}/seed42/{arm_}_object.ckpt", map_location="cpu", weights_only=False).eval(); j = m.get_level(2)
    for p in m.parameters(): p.requires_grad_(False)
    d_max, d_min = int(j.seg_d_max), int(j.seg_d_min); Ls = list(range(d_min, d_max + 1)); cls = {}
    with torch.no_grad():
        for L in Ls:
            _, _, aL = segment_states_and_actions(j, temb, tact, torch.full((ti.numel(), Kc), L, dtype=torch.long), d_max); cls[L] = aL.float().reshape(-1, aL.shape[-1])
    A = cls[Ls[0]].shape[-1]; q = j.latent_action_queue.detach().float().reshape(-1, A)
    qm, qs = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4); lo, hi = torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
    mu = {L: cls[L].mean(0) for L in Ls}; mbar = torch.stack([mu[L] for L in Ls]).mean(0)
    wv = torch.stack([cls[L].var(0, unbiased=False) for L in Ls]).mean(0); ws = wv.sqrt().clamp_min(1e-6); between = float(torch.stack([(mu[L] - mbar).pow(2).sum() for L in Ls]).mean()); within = float(wv.sum())
    return dict(j=j, d_max=d_max, d_min=d_min, Ls=Ls, cls=cls, mu=mu, A=A, q=q, qm=qm, qs=qs, lo=lo, hi=hi, ws=ws, between=between, within=within, noise_ws=rms(qs / ws), fact=bool(getattr(j, "factored", False)))
G = geometry(arm); j, d_max, Ls, A, q, qm, qs, lo, hi, ws, mu, cls, fact = (G[k] for k in ("j", "d_max", "Ls", "A", "q", "qm", "qs", "lo", "hi", "ws", "mu", "cls", "fact"))
kind = "control" if "_nd" in arm else ("plain" if "fixed2" in arm else "length_loss")
de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
def rollout(h_, a_):
    hs, cur = [], h_
    for k in range(a_.shape[1]):
        e_ = j.predict(cur[:, None], j.action_embed(a_[:, k][:, None]).float() + de2)[:, 0]
        cur = e_ if not fact else j.factored_combine(cur[:, None], a_[:, k][:, None], torch.full((cur.shape[0], 1), 2.0), e_[:, None])[:, 0]
        hs.append(cur)
    return torch.stack(hs, 1)
size = lambda z_, a_: nrm(rollout(z_, a_[:, None])[:, 0] - z_)
starts, lens = table_items(vt, vc, 1 + K * 2, n_segments=K); idx = torch.randperm(starts.numel(), generator=torch.Generator().manual_seed(0))[:60 if QUICK else 400]
emb, act = vc.span(starts[idx], 1 + K * 2)
with torch.no_grad(): hW, _, aW = segment_states_and_actions(j, emb, act, lens[idx], d_max)
hW, aW = hW.float(), aW.float(); st = float(nrm(hW[:, 1:] - hW[:, :-1]).median()); z, a0 = hW[:, 0], aW[:, 0]; n = z.shape[0]
# length-2-only queue: the file the q2 runs used (QUEUE_OVERRIDE), else the same recipe on the training sample
p2 = f"{H}/ckpts/{env}/{arm}/seed42/len2_queue.pt"; q2src = "len2_queue.pt" if os.path.exists(p2) else ("training sample, length 2" if 2 in cls else None)
q2 = torch.load(p2, map_location="cpu", weights_only=False)["codes"].float() if os.path.exists(p2) else cls.get(2)
q2m, q2s = q2.mean(0), q2.std(0, unbiased=False).clamp_min(1e-4); lo2, hi2 = torch.quantile(q2, 0.02, dim=0), torch.quantile(q2, 0.98, dim=0)
# subspaces: P = span of class-mean differences (if more than one class), R = random 2-D subspace
Bm = torch.linalg.qr(torch.stack([mu[Ls[i + 1]] - mu[Ls[i]] for i in range(len(Ls) - 1)], 1))[0].T.contiguous() if len(Ls) > 1 else None
Rm = torch.linalg.qr(torch.randn(A, 2, generator=torch.Generator().manual_seed(7)))[0].T.contiguous()
inP = lambda x, B_: (x @ B_.T) @ B_
r = {"env": env, "kind": kind, "A": int(A), "lengths": Ls, "step_true": st, "queue_n": int(len(q)), "len2_queue_source": q2src, "len2_queue_n": int(len(q2)), "ref": ref,
     "planner_recipe": "mean = queue.mean(0); std = queue.std(0, unbiased=False) per dimension; var_scale 1.0; sample 0 = mean, others + N(0,1)*std; starts not clipped; clip to 2%..98% queue quantiles per dimension after every step"}
dq = ((q - qm) / qs); dqw = ((q - qm) / ws)
r["N2"] = {"queue_total_var": rnd(qs.pow(2).sum()), "sample_between_var": rnd(G["between"]), "sample_within_var": rnd(G["within"]), "between_share": rnd(G["between"] / (G["between"] + G["within"])),
           "queue_total_over_within": rnd(float(qs.pow(2).sum()) / G["within"]), "len2_queue_total_var": rnd(q2s.pow(2).sum()), "len2_queue_total_over_within": rnd(float(q2s.pow(2).sum()) / G["within"]),
           "noise_ws": rnd(G["noise_ws"]), "noise_ws_len2_queue": rnd(rms(q2s / ws)), "qs_over_ws_per_dim": [rnd(x) for x in (qs / ws)], "len2_qs_over_ws_per_dim": [rnd(x) for x in (q2s / ws)],
           "mean_to_nearest_qstd": rnd((dq.pow(2).mean(1).sqrt()).min()), "mean_to_nearest_ws": rnd((dqw.pow(2).mean(1).sqrt()).min()), "len2_mean_minus_mean_ws": rnd(rms((q2m - qm) / ws)),
           "box_width_ws": rnd(rms((hi - lo) / ws)), "len2_box_width_ws": rnd(rms((hi2 - lo2) / ws))}
if Bm is not None:
    cq = (q - qm) @ Bm.T; r["N2"]["queue_std_in_P"] = [rnd(x) for x in cq.std(0, unbiased=False)]
    r["N2"]["within_std_in_P"] = [rnd(x) for x in torch.stack([((cls[L] - mu[L]) @ Bm.T).var(0, unbiased=False) for L in Ls]).mean(0).sqrt()]
print(arm, "N2", json.dumps(r["N2"]), flush=True)
if "N" in PART:
    D = 8; gen = torch.Generator().manual_seed(5); e = torch.randn(n, D, A, generator=gen); zz = z[:, None].expand(n, D, z.shape[-1]).reshape(n * D, -1); N1, N1c, N1q2 = {}, {}, {}
    with torch.no_grad():
        for s in (0, 0.25, 0.5, 1, 1.5, 2):
            a_ = (qm + s * e * qs).reshape(n * D, A); N1[str(s)] = rnd(md(size(zz, a_)) / st); N1c[str(s)] = rnd(md(size(zz, a_.clamp(lo, hi))) / st)
            N1q2[str(s)] = rnd(md(size(zz, (q2m + s * e * q2s).reshape(n * D, A))) / st)
        nz = e * qs; N3 = {"both": rnd(md(size(zz, (qm + nz).reshape(n * D, A))) / st), "none": N1["0"]}
        for nm, B_ in (("P", Bm), ("R", Rm)):
            if B_ is None: continue
            pin = inP(nz, B_); N3[nm + "_only"] = rnd(md(size(zz, (qm + pin).reshape(n * D, A))) / st); N3[nm + "_rest_only"] = rnd(md(size(zz, (qm + nz - pin).reshape(n * D, A))) / st)
            N3[nm + "_rms_ws"] = rnd(rms(pin / ws)); N3[nm + "_rest_rms_ws"] = rnd(rms((nz - pin) / ws))
        N3["true"] = rnd(md(size(z, a0)) / st)
    r["N1"], r["N1_clipped_to_box"], r["N1_len2_queue"], r["N3"] = N1, N1c, N1q2, N3; print(arm, "N1", json.dumps(N1), "clipped", json.dumps(N1c), "len2 queue", json.dumps(N1q2), flush=True); print(arm, "N3", json.dumps(N3), flush=True)
    nj = 30 if QUICK else 100
    def jac(zb, ab):
        """Central finite differences, step 0.02 queue-std per dimension (forward-mode autograd is not implemented for the CPU attention kernel)."""
        cols = []
        with torch.no_grad():
            for k in range(A):
                v = torch.zeros_like(ab); hk = 0.02 * float(qs[k]); v[:, k] = hk
                cols.append((rollout(zb, (ab + v)[:, None])[:, 0] - rollout(zb, (ab - v)[:, None])[:, 0]) / (2 * hk))
        return torch.stack(cols, -1)                                                            # (n, D, A)
    N4 = {}
    for nm, ab in (("queue_mean", qm.expand(nj, A).clone()), ("true", a0[:nj].clone())):
        J = jac(z[:nj], ab).detach() / st
        for un, sc in (("abs", torch.ones(A)), ("qstd", qs), ("ws", ws)):
            sv = torch.linalg.svdvals(J * sc.view(1, 1, A)); N4[f"{nm}_top_{un}"] = rnd(md(sv[:, 0])); N4[f"{nm}_fro_{un}"] = rnd(md(sv.pow(2).sum(1).sqrt()))
    r["N4"] = N4; print(arm, "N4", json.dumps(N4), flush=True)
    rep[arm] = r; json.dump(rep, open(out, "w"), indent=1)
if "C" in PART:
    ec = Cache(f"{H}/l3cache/evaltraj_{env}_l1.pt", "cpu"); tasks = sorted(ec.eps); tasks = tasks[:4] if QUICK else tasks; h0s, gs = [], []
    for e_ in tasks:
        T = ec.T2[e_]; nn_ = (T - 1) // 2; em, ac = ec.episode(e_)
        with torch.no_grad(): h, _, _ = segment_states_and_actions(j, em[None, : 2 * nn_ + 1], ac[None, : 2 * nn_ + 1], torch.full((1, nn_), 2, dtype=torch.long), d_max)
        h0s.append(h[0, 0].float()); gs.append(h[0, -1].float())
    h0, g_ = torch.stack(h0s), torch.stack(gs); nb = h0.shape[0]; d0 = ((h0 - g_) ** 2).sum(-1).clamp_min(1e-9)
    hh, gg, dd = h0.repeat_interleave(S, 0), g_.repeat_interleave(S, 0), d0.repeat_interleave(S, 0)
    PB = Bm if Bm is not None else Rm
    def search(name, mean, kick, lo_, hi_):
        """kick: unit normal noise (nb, S, KT, A) -> absolute perturbation of the starts.  Starts are not clipped; the box applies after every step (the planner's recipe)."""
        gen = torch.Generator().manual_seed(1000); e0 = torch.randn(nb, S, KT, A, generator=gen); pert = kick(e0); pert[:, 0] = 0
        pp = pert[:, 1:]; pin = inP(pp, PB); o = {"noise_ws": rnd(rms(pp / ws)), "noise_ws_inP": rnd(rms(pin / ws)), "noise_ws_rest": rnd(rms((pp - pin) / ws)), "mean_shift_ws": rnd(rms((mean - qm) / ws)), "box_width_ws": rnd(rms((hi_ - lo_) / ws))}
        a = (mean.view(1, 1, 1, -1) + pert).reshape(nb * S, KT, A).clone().requires_grad_(True); opt = torch.optim.AdamW([a], lr=LR); best = torch.zeros(STEPS, nb); snaps = {}
        steps_of = lambda W: nrm(torch.cat([hh[:, None], W], 1).diff(dim=1)) / st
        for step in range(STEPS):
            W = rollout(hh, a); cp = ((W[:, -1] - gg) ** 2).sum(-1) / dd
            opt.zero_grad(); cp.sum().backward(); bi = cp.detach().view(nb, S).argmin(1); best[step] = cp.detach().view(nb, S)[torch.arange(nb), bi]
            snaps[step] = (steps_of(W.detach()).mean(1).view(nb, S)[torch.arange(nb), bi], best[step].clone())
            if step == 0: o["start_step_all"] = rnd(md(steps_of(W.detach()).mean(1))); o["start_step_mean_plan"] = rnd(md(steps_of(W.detach()).mean(1).view(nb, S)[:, 0]))
            opt.step()
            with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo_), hi_))
        stop = stop_point(best); ar = torch.arange(nb); bs = torch.stack([snaps[t][1] for t in range(STEPS)]); ss = torch.stack([snaps[t][0] for t in range(STEPS)]); si = (stop - 1).clamp(0, STEPS - 1)
        o.update(start_left=rnd(md(bs[0].sqrt())), start_step=rnd(md(ss[0])), left=rnd(md(bs[si, ar].sqrt())), found_step=rnd(md(ss[si, ar])), arrive=rnd((bs[si, ar].sqrt() < 0.3).float().mean()), stop_it=rnd(md(stop.float())),
                 left_end=rnd(md(bs[-1].sqrt())), step_end=rnd(md(ss[-1])), arrive_end=rnd((bs[-1].sqrt() < 0.3).float().mean()))
        r.setdefault("C", {})[name] = o; rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print(arm, name, json.dumps(o), flush=True)
    planner = lambda e0: e0 * qs
    SPLIT = bool(int(os.environ.get("SN_SPLIT", 0)))                                                                  # Dec 7: separate the mean from the clip box (follow-up to C3b)
    if SPLIT and kind == "length_loss":
        search("Mq2", q2m, planner, lo, hi); search("Bq2", qm, planner, lo2, hi2)                                         # Mq2: only the mean from the length-2 queue.  Bq2: only the clip box from it.
        r["complete"] = "split"; rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print("done", flush=True); sys.exit(0)
    search("base", qm, planner, lo, hi)
    if kind == "length_loss":
        cqP = ((q - qm) @ Bm.T).std(0, unbiased=False); wP = torch.stack([((cls[L] - mu[L]) @ Bm.T).var(0, unbiased=False) for L in Ls]).mean(0).sqrt(); f = (wP / cqP).clamp(max=1.0); r["C1_factors"] = [rnd(x) for x in f]
        cmp_ = torch.linalg.qr(torch.eye(A) - Bm.T @ Bm)[0][:, : A - Bm.shape[0]].T.contiguous()                          # orthonormal basis of the rest (complement of P)
        def c1(e0): nz = e0 * qs; c = nz @ Bm.T; return nz - c @ Bm + (c * f) @ Bm
        def c1r(e0): nz = e0 * qs; c = nz @ cmp_.T; return nz - c @ cmp_ + (c * f[: cmp_.shape[0]]) @ cmp_
        search("C1", qm, c1, lo, hi); search("C1r", qm, c1r, lo, hi)
        search("C3a", qm, lambda e0: e0 * q2s, lo, hi); search("C3b", q2m, planner, lo2, hi2); search("q2", q2m, lambda e0: e0 * q2s, lo2, hi2)
    else:
        if ref:
            Gr = geometry(ref); mlt = Gr["noise_ws"] / G["noise_ws"]; r["C2_ref_noise_ws"] = rnd(Gr["noise_ws"]); r["C2_multiplier"] = rnd(mlt); print(arm, "C2 multiplier", rnd(mlt), "ref noise_ws", rnd(Gr["noise_ws"]), "own", rnd(G["noise_ws"]), flush=True)
            search("C2", qm, lambda e0: e0 * qs * mlt, lo, hi)
        search("x1.5", qm, lambda e0: e0 * qs * 1.5, lo, hi); search("x2", qm, lambda e0: e0 * qs * 2.0, lo, hi)
r["complete"] = PART; rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print("done", flush=True)
