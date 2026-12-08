"""Dec 6: WHY does the search of the length-loss model reach far goals?  CPU, nothing trained.  The evaluation holds the length input at 2 for every
arm (the _fd2 twins), and the planner's distance is the same in every arm, so the difference must be in what a latent action does to the imagined state.
A (validation windows, real state z, true latent action a; sizes in units of the median true length-2 step):
  step_true_action  size of the imagined move for the true latent action
  box_max           the largest imagined move the planner's search box (2-98% of training latent actions) allows: 40 ascent steps on |step(z, a) - z|
  grow1 / rand1     size after moving a by 1 queue-std (RMS) along the direction that grows the move / along a random direction
B (the 50 evaluation tasks, the planner's search: AdamW 0.1, starts = queue mean + noise, box, early stop; score = squared distance of the plan's end to the goal):
  start_step, found_step   mean imagined step of the best STARTING plan and of the FOUND plan (are bigger moves chosen by the search, or there from the start?)
  start_left, left, arrive share of the way left for the best starting plan and at the planner's stop; share of tasks ending within 0.3
  drop03, drop1            amplification: relative fall of the score after ONE step of 0.3 / 1 queue-std (RMS) down the gradient, from the starting plans
  cap_left, cap_arrive     causal: the same search with imagined steps held to at most CAP true steps (penalty); cap_step = the found plan's mean step
usage: diag_lenmech.py ENV TAG ARM [ARM ...]    LM_QUICK=1"""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0); QUICK = bool(int(os.environ.get("LM_QUICK", 0)))
S = 8 if QUICK else 32; STEPS = 40 if QUICK else 90; LR = 0.1; MIN_ITS, PATIENCE, REL = 30, 5, 1e-2; KT = {"ant": 9, "fourroom": 12}[env]; K = 8; CAP = float(os.environ.get("LM_CAP", 1.0))
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt'}.get(env, env + '_l1_val.pt') }", "cpu"); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
out = f"{H}/results/diag/lenmech_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(torch.as_tensor(v).float().nanmedian()); nrm = lambda x: x.norm(dim=-1)
def stop_point(best):
    n = best.shape[1]; ref = torch.full((n,), float("inf")); stalled = torch.zeros(n, dtype=torch.long); stop = torch.full((n,), best.shape[0], dtype=torch.long); done = torch.zeros(n, dtype=torch.bool)
    for t in range(best.shape[0]):
        imp = ((ref - best[t]) > REL * ref.abs().clamp_min(1e-12)) | ~torch.isfinite(ref)
        ref = torch.where(imp & ~done, best[t], ref); stalled = torch.where(imp, torch.zeros_like(stalled), stalled + 1)
        s_ = (~done) & (t + 1 >= MIN_ITS) & (stalled >= PATIENCE); stop[s_] = t + 1; done |= s_
    return stop
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        for p in m.parameters(): p.requires_grad_(False)
        de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
        def rollout(h_, a_):
            hs, cur = [], h_
            for k in range(a_.shape[1]):
                e_ = j.predict(cur[:, None], j.action_embed(a_[:, k][:, None]).float() + de2)[:, 0]
                cur = e_ if not fact else j.factored_combine(cur[:, None], a_[:, k][:, None], torch.full((cur.shape[0], 1), 2.0), e_[:, None])[:, 0]
                hs.append(cur)
            return torch.stack(hs, 1)
        starts, lens = table_items(vt, vc, 1 + K * 2, n_segments=K); idx = torch.randperm(starts.numel(), generator=torch.Generator().manual_seed(0))[:60 if QUICK else 400]
        emb, act = vc.span(starts[idx], 1 + K * 2)
        with torch.no_grad(): hW, _, aW = segment_states_and_actions(j, emb, act, lens[idx], d_max)
        hW, aW = hW.float(), aW.float(); A = aW.shape[-1]; st = float(nrm(hW[:, 1:] - hW[:, :-1]).median())
        q = getattr(j, "latent_action_queue", None); q = q.detach().float().reshape(-1, A) if (torch.is_tensor(q) and q.numel() > 0) else aW.reshape(-1, A)
        qm, qs, lo, hi = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
        size = lambda z_, a_: nrm(rollout(z_, a_[:, None])[:, 0] - z_)
        z, a0 = hW[:, 0], aW[:, 0]; r = {"env": env, "step_true": st, "queue_n": int(len(q)), "box_width_std": md((hi - lo) / qs)}
        r["step_true_action"] = md(size(z, a0)) / st; r["step_queue_mean"] = md(size(z, qm.expand_as(a0))) / st
        a = a0.clone().requires_grad_(True); s0 = size(z, a); g = torch.autograd.grad(s0.sum(), a)[0] * qs; u = g / nrm(g)[:, None].clamp_min(1e-12) * A ** 0.5
        rd = torch.randn(a0.shape, generator=torch.Generator().manual_seed(1)); rd = rd / nrm(rd)[:, None] * A ** 0.5
        with torch.no_grad():
            r["grow1"] = md(size(z, (a0 + u * qs).clamp(lo, hi))) / st; r["rand1"] = md(size(z, (a0 + rd * qs).clamp(lo, hi))) / st
            r["grow1_free"] = md(size(z, a0 + u * qs)) / st
        a = a0.clone().requires_grad_(True); opt = torch.optim.Adam([a], lr=0.1)
        for _ in range(40):
            opt.zero_grad(); (-size(z, a).sum()).backward(); opt.step()
            with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
        with torch.no_grad(): r["box_max"] = md(size(z, a)) / st
        ec = Cache(f"{H}/l3cache/evaltraj_{env}_l1.pt", "cpu"); tasks = sorted(ec.eps); tasks = tasks[:4] if QUICK else tasks; h0s, gs = [], []
        for e in tasks:
            T = ec.T2[e]; n = (T - 1) // 2; em, ac = ec.episode(e)
            with torch.no_grad(): h, _, _ = segment_states_and_actions(j, em[None, : 2 * n + 1], ac[None, : 2 * n + 1], torch.full((1, n), 2, dtype=torch.long), d_max)
            h0s.append(h[0, 0].float()); gs.append(h[0, -1].float())
        h0, g_ = torch.stack(h0s), torch.stack(gs); nb = h0.shape[0]; d0 = ((h0 - g_) ** 2).sum(-1).clamp_min(1e-9)
        hh, gg, dd = h0.repeat_interleave(S, 0), g_.repeat_interleave(S, 0), d0.repeat_interleave(S, 0); r["task_dist_steps"] = md(d0.sqrt()) / st
        def search(cap):
            gen = torch.Generator().manual_seed(1000); noise = torch.randn(nb, S, KT, A, generator=gen) * qs; noise[:, 0] = 0
            a = (qm.view(1, 1, 1, -1) + noise).clamp(lo, hi).reshape(nb * S, KT, A).requires_grad_(True); opt = torch.optim.AdamW([a], lr=LR); best = torch.zeros(STEPS, nb); o = {}; snaps = {}
            steps_of = lambda W: nrm(torch.cat([hh[:, None], W], 1).diff(dim=1)) / st
            for step in range(STEPS):
                W = rollout(hh, a); cp = ((W[:, -1] - gg) ** 2).sum(-1) / dd; c = cp + (cap[1] * (torch.relu(steps_of(W) - cap[0]) ** 2).mean(1) if cap else 0)
                opt.zero_grad(); c.sum().backward(); bi = c.detach().view(nb, S).argmin(1); best[step] = cp.detach().view(nb, S)[torch.arange(nb), bi]
                snaps[step] = (steps_of(W.detach()).mean(1).view(nb, S)[torch.arange(nb), bi], best[step].clone())
                if step == 0 and not cap:
                    gd = a.grad * qs; dirn = gd / gd.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-12) * (KT * A) ** 0.5
                    with torch.no_grad():
                        for cc, nm in ((0.3, "drop03"), (1.0, "drop1")):
                            cp2 = ((rollout(hh, (a - cc * dirn * qs).clamp(lo, hi))[:, -1] - gg) ** 2).sum(-1) / dd; o[nm] = md((cp.detach() - cp2) / cp.detach())
                        o["grad_rel"] = md(gd.flatten(1).norm(dim=1) / cp.detach())
                opt.step()
                with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
            stop = stop_point(best); ar = torch.arange(nb); bs = torch.stack([snaps[t][1] for t in range(STEPS)]); ss = torch.stack([snaps[t][0] for t in range(STEPS)]); si = (stop - 1).clamp(0, STEPS - 1)
            o.update(start_left=md(bs[0].sqrt()), start_step=md(ss[0]), left=md(bs[si, ar].sqrt()), found_step=md(ss[si, ar]), arrive=float((bs[si, ar].sqrt() < 0.3).float().mean()), stop_it=md(stop.float()),
                     left_end=md(bs[-1].sqrt()), step_end=md(ss[-1]), arrive_end=float((bs[-1].sqrt() < 0.3).float().mean()))
            return o
        r.update(search(None)); cr = search((CAP, 10.0)); r.update({"cap_" + k: v for k, v in cr.items() if k in ("left", "found_step", "arrive", "left_end", "arrive_end", "step_end")})
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print(arm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-1800:], flush=True)
        if QUICK: raise
print("done", flush=True)
