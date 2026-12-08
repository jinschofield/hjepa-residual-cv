"""Dec 6: why does the residual top level plan better?  CPU only.  Nothing is trained; validation windows and evaluation trips are only read.
Known before this test: on the data, plain and residual predict equally well (one step and open loop, diag_compose2).  So a plan that reaches the
goal exists in both models.  This test asks whether the planner's SEARCH finds it, and what in the model decides that.
Two test beds, same search (the planner's: AdamW lr 0.1, starts = queue mean + N(0, queue std), clip to the 2-98% box, length input 2, score =
squared state-space distance of the plan's end to the goal / at the start; early stop min_its 30, patience 5, rel 1e-2 applied afterwards to the
recorded best score, so one run of GF_STEPS steps gives both the planner's result and the result of a longer search):
  win    validation windows of K true length-2 segments: start h0, goal = the TRUE state K segments later, true plan a* known
  task   (ant, fourroom) the 50 evaluation tasks: start and goal of the trip, K = the planner's horizon
Per arm and bed:
  true_left          sqrt(score) of the true plan a* (win only): what the model itself says a correct plan leaves
  left_at[it]        median over windows of sqrt(best score) after it steps;  stop_it, left_stop: at the planner's early stop
  grad_k             mean |d score / d a_k| per plan step k at step 0 and step 30, in queue-std units, divided by its mean over k
  persist_k          (win) swap a*_k for another window's a*_k: size of the change of the END state / size of the change of the state right
                     after step k.  1 = a move made early is still there at the end; below 1 = the model forgets it; above = it grows
  sens_k             (win) the same swap: change of the state right after step k / the median true one-step change
  found plan         steps of the found plan relative to the median true step (step_ratio), share of its values on the box limit (at_box),
                     mean distance of its latent actions to the nearest stored training one / mean norm (off_data)
Dec 6, second pass (this file, diag_gradflow2.py; ant and fourroom): where do the imagined states of the found plan go?
  offman_k           distance of each imagined state of the found plan to the nearest REAL training state / the median nearest-neighbour distance among
                     real states (1 = as close to the data as real states are to each other); offman_true_k = the same for the open-loop rollout of true plans
  xyprog_k           read-out position of each imagined state (linear ridge read-out fitted on training-pool states, as in diag_farplan3): share of the
                     start-to-goal distance covered;  xydev_k = its distance from the straight start-goal line / start-to-goal distance
  step_k             imagined state-space step / median true step, per plan step
GF_MAN=w (third pass, causal in imagination): the search's score gets the extra term w * mean_k relu(offman_k - ref)^2 / ref^2, ref = the largest
offman of true-plan rollouts, so imagined states must stay as near real states as correct plans' rollouts are.  Plans are chosen by the total;
the reported left is the plain score of the chosen plan.
usage: diag_gradflow2.py ENV TAG ARM [ARM ...]      GF_QUICK=1: 4 windows, 8 starts, 40 steps, errors raised"""
import json, os, sys, time, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0)
QUICK = bool(int(os.environ.get("GF_QUICK", 0))); K = int(os.environ.get("GF_K", 8)); N = 4 if QUICK else int(os.environ.get("GF_N", 40)); S = 8 if QUICK else int(os.environ.get("GF_S", 32))
STEPS = 40 if QUICK else int(os.environ.get("GF_STEPS", 300)); LR = 0.1; MIN_ITS, PATIENCE, REL = 30, 5, 1e-2; MARKS = [m_ for m_ in (1, 5, 10, 20, 30, 60, 90, 150, 300, 600) if m_ <= STEPS]
KT = {"ant": 9, "fourroom": 12}.get(env); BEDS = os.environ.get("GF_BEDS", "win:task").split(":")
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt'}.get(env, env + '_l1_val.pt') }", "cpu"); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
out = f"{H}/results/diag/gradflow2_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(torch.as_tensor(v).float().median())
CFX = {"ant": "visual_antmaze_medium_stitch_val.h5", "fourroom": "fourroom_tp35_d1_val.h5"}[env]; NSEG = 4
fx = h5py.File(f"{H}/{CFX}", "r"); XY = torch.tensor(fx["xy"][:], dtype=torch.float32); EP_OFF = fx["ep_offset"][:]; EP_LEN = fx["ep_len"][:]
rng = np.random.default_rng(0); eps_ = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps_); eps_ = eps_[:3000]
def items(ep_list, per_ep, cap):
    o = []
    for e in ep_list:
        ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(per_ep, len(ks)), replace=False): o.append((e, int(k)))
    rng.shuffle(o); return o[:cap]
xy_of = lambda it: torch.stack([XY[torch.as_tensor(EP_OFF[e] + (k + 2 * np.arange(NSEG + 1)) * (EP_LEN[e] // vc.T2[e]))] for e, k in it])
it_pool = items(eps_, max(1, int(np.ceil(4096 / len(eps_)))), 600 if QUICK else 4096); xyP = xy_of(it_pool); st_ = lambda it: torch.as_tensor([vc.off[e] + k for e, k in it], dtype=torch.long)
def stop_point(best):                                                            # best: (steps, n) recorded best score per step -> the planner's early stop per item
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
        t_arm = time.time(); m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        for p in m.parameters(): p.requires_grad_(False)
        de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
        def rollout(h_, a_):
            hs, cur = [], h_
            for k in range(a_.shape[1]):
                e_ = j.predict(cur[:, None], j.action_embed(a_[:, k][:, None]).float() + de2)[:, 0]
                cur = e_ if not fact else j.factored_combine(cur[:, None], a_[:, k][:, None], torch.full((cur.shape[0], 1), 2.0), e_[:, None])[:, 0]
                hs.append(cur)
            return torch.stack(hs, 1)
        starts, lens = table_items(vt, vc, 1 + K * 2, n_segments=K); idx = torch.randperm(starts.numel(), generator=torch.Generator().manual_seed(0))[:max(N, 600 if not QUICK else 60)]
        emb, act = vc.span(starts[idx], 1 + K * 2)
        with torch.no_grad(): hW, _, aW = segment_states_and_actions(j, emb, act, lens[idx], d_max)
        hW, aW = hW.float(), aW.float(); A = aW.shape[-1]; step_true = float((hW[:, 1:] - hW[:, :-1]).norm(dim=-1).median())
        q = getattr(j, "latent_action_queue", None); q = q.detach().float().reshape(-1, A) if (torch.is_tensor(q) and q.numel() > 0) else aW.reshape(-1, A)
        qm, qs, lo, hi = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
        qsub = q[torch.randperm(len(q), generator=torch.Generator().manual_seed(0))[:20000]]
        e2, a2 = vc.span(st_(it_pool), 2 * NSEG + 2)
        with torch.no_grad(): hP = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max)[0].float()
        X = hP.reshape(-1, hP.shape[-1]); Y = xyP.reshape(-1, 2); mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1)
        ntr = int(0.8 * len(Xs)); Wp = torch.linalg.solve(Xs[:ntr].T @ Xs[:ntr] + 10.0 * torch.eye(Xs.shape[1]), Xs[:ntr].T @ Y[:ntr])
        r2 = float(1 - ((Xs[ntr:] @ Wp - Y[ntr:]) ** 2).sum() / ((Y[ntr:] - Y[ntr:].mean(0)) ** 2).sum()); pos = lambda h: torch.cat([(h - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ Wp
        pool = X; sub = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(0))[:2000]]; dd_ = torch.cdist(sub, pool); dd_[dd_ < 1e-4] = float("inf"); nn0 = float(dd_.min(1).values.median())                 # nearest OTHER real state (overlapping windows repeat states)
        MAN = float(os.environ.get("GF_MAN", 0)); psub = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(1))[:6000]]
        def pen_of(Wall, ref):
            om = torch.cdist(Wall.reshape(-1, Wall.shape[-1]), psub).min(1).values.view(Wall.shape[:-1]) / nn0
            return MAN * (torch.relu(om - ref) ** 2).mean(1) / ref ** 2
        offman = lambda z: torch.cdist(z.reshape(-1, z.shape[-1]), pool).min(1).values.view(z.shape[:-1]) / nn0
        r = {"probe_r2_val": r2, "nn0": nn0, "env": env, "factored": fact, "mode": getattr(j, "factored_mode", None), "K": K, "S": S, "steps": STEPS, "step_true": step_true, "queue": int(len(q))}
        # ---- persistence and sensitivity on the true plan
        with torch.no_grad():
            n_ = hW.shape[0]; base = rollout(hW[:, 0], aW); perm = torch.roll(torch.arange(n_), 1); pers, sens = [], []
            for k in range(K):
                a2 = aW.clone(); a2[:, k] = aW[perm, k]; alt = rollout(hW[:, 0], a2)
                now = (alt[:, k] - base[:, k]).norm(dim=-1); end = (alt[:, -1] - base[:, -1]).norm(dim=-1); pers.append(md(end / now.clamp_min(1e-9))); sens.append(md(now) / step_true)
            r["persist_k"], r["sens_k"] = pers, sens
            r["offman_true_k"] = offman(base[:200]).median(0).values.tolist(); r["offman_real"] = md(offman(hW[200:400, 1:]))
            r["true_left_win"] = md((((base[:, -1] - hW[:, -1]) ** 2).sum(-1) / ((hW[:, 0] - hW[:, -1]) ** 2).sum(-1).clamp_min(1e-9)).sqrt())
        REF = max(r["offman_true_k"]); r["man_w"], r["man_ref"] = MAN, REF
        beds = {"win": (hW[:N, 0], hW[:N, -1], K)}
        if KT and "task" in BEDS and os.path.exists(f"{H}/l3cache/evaltraj_{env}_l1.pt"):
            ec = Cache(f"{H}/l3cache/evaltraj_{env}_l1.pt", "cpu"); tasks = sorted(ec.eps); tasks = tasks[:4] if QUICK else tasks; h0s, gs = [], []
            for e in tasks:
                T = ec.T2[e]; n = (T - 1) // 2; em, ac = ec.episode(e)
                with torch.no_grad(): h, _, _ = segment_states_and_actions(j, em[None, : 2 * n + 1], ac[None, : 2 * n + 1], torch.full((1, n), 2, dtype=torch.long), d_max)
                h0s.append(h[0, 0].float()); gs.append(h[0, -1].float())
            beds["task"] = (torch.stack(h0s), torch.stack(gs), KT)
        for bed, (h0, g, Kb) in beds.items():
            if bed not in BEDS: continue
            t0 = time.time(); nb = h0.shape[0]; d0 = ((h0 - g) ** 2).sum(-1).clamp_min(1e-9); gen = torch.Generator().manual_seed(1000)
            noise = torch.randn(nb, S, Kb, A, generator=gen) * qs; noise[:, 0] = 0
            a = (qm.view(1, 1, 1, -1) + noise).clamp(lo, hi).reshape(nb * S, Kb, A).requires_grad_(True); opt = torch.optim.AdamW([a], lr=LR)
            hh, gg, dd = h0.repeat_interleave(S, 0), g.repeat_interleave(S, 0), d0.repeat_interleave(S, 0); best = torch.zeros(STEPS, nb); grads = {}; snaps = {}
            for step in range(STEPS):
                Wall = rollout(hh, a); cp = ((Wall[:, -1] - gg) ** 2).sum(-1) / dd; c = cp + (pen_of(Wall, REF) if MAN else 0); opt.zero_grad(); c.sum().backward()
                if step in (0, 30): gk = (a.grad * qs).norm(dim=-1).mean(0); grads[step] = (gk / gk.mean()).tolist(); grads[f"abs{step}"] = float(gk.mean())
                best[step] = cp.detach().view(nb, S)[torch.arange(nb), c.detach().view(nb, S).argmin(1)]; snaps[step] = None
                if step + 1 in MARKS or step + 1 == MIN_ITS: snaps[step] = a.detach().clone()
                opt.step()
                with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
            run_best = torch.cummin(best, 0).values; stop = stop_point(best); left_stop = best[(stop - 1).clamp(0, STEPS - 1), torch.arange(nb)].sqrt()
            def describe(av):
                with torch.no_grad():
                    W = rollout(hh, av); cpure = ((W[:, -1] - gg) ** 2).sum(-1) / dd; bi = (cpure + (pen_of(W, REF) if MAN else 0)).view(nb, S).argmin(1); cf = cpure.view(nb, S)[torch.arange(nb), bi][:, None]; Wb = W.view(nb, S, Kb, -1)[torch.arange(nb), bi]; ab = av.view(nb, S, Kb, A)[torch.arange(nb), bi]
                    st = torch.cat([(Wb[:, :1] - h0[:, None]), Wb[:, 1:] - Wb[:, :-1]], 1).norm(dim=-1) / step_true
                    x = ab.reshape(-1, A); dmin = torch.cdist(x, qsub).min(1).values
                    px, p0, pg = pos(Wb), pos(h0), pos(g); d0xy = (pg - p0).norm(dim=-1).clamp_min(1e-6); u = (pg - p0) / d0xy[:, None]; rel = px - p0[:, None]
                    along = (rel * u[:, None]).sum(-1); dev = (rel - along[..., None] * u[:, None]).norm(dim=-1)
                    extra = {"offman_k": offman(Wb).median(0).values.tolist(), "step_k": st.median(0).values.tolist(), "xyprog_k": (1 - (px - pg[:, None]).norm(dim=-1) / d0xy[:, None]).median(0).values.tolist(),
                             "xydev_k": (dev / d0xy[:, None]).median(0).values.tolist(), "xy_left": md((px[:, -1] - pg).norm(dim=-1) / d0xy)}
                    return {**extra, "left": md(cf.min(1).values.sqrt()), "step_ratio": md(st), "step_ratio_max": md(st.max(1).values), "at_box": float(((ab <= lo + 1e-6) | (ab >= hi - 1e-6)).float().mean()),
                            "off_data": float(dmin.mean() / x.norm(dim=-1).mean()), "path_over_net": md(st.sum(1) * step_true / (Wb[:, -1] - h0).norm(dim=-1).clamp_min(1e-9))}
            rb = {"n": nb, "K": Kb, "left_at": {str(m_): md(best[m_ - 1].sqrt()) for m_ in MARKS}, "best_left_at": {str(m_): md(run_best[m_ - 1].sqrt()) for m_ in MARKS},
                  "arrive_at": {str(m_): float((best[m_ - 1].sqrt() < 0.3).float().mean()) for m_ in MARKS}, "stop_it": md(stop), "left_stop": md(left_stop), "arrive_stop": float((left_stop < 0.3).float().mean()),
                  "grad_k_0": grads.get(0), "grad_k_30": grads.get(30), "grad_abs_0": grads.get("abs0"), "grad_abs_30": grads.get("abs30"),
                  "plan_at_min_its": describe(snaps[MIN_ITS - 1]), "plan_at_end": describe(a.detach()), "per_item_left_stop": left_stop.tolist(), "per_item_left_end": best[-1].sqrt().tolist(), "sec": time.time() - t0}
            r[bed] = rb; print(arm, bed, "stop", rb["stop_it"], "left_stop", round(rb["left_stop"], 3), "left_end", round(rb["plan_at_end"]["left"], 3), flush=True)
            for w_ in ("plan_at_min_its", "plan_at_end"): print("   ", w_, json.dumps({k: ([round(x, 2) for x in v] if isinstance(v, list) else round(v, 3)) for k, v in rb[w_].items()}), flush=True)
        print(arm, "probe_r2", round(r2, 3), "offman_true_k", [round(x, 2) for x in r["offman_true_k"]], "offman_real", round(r["offman_real"], 2), flush=True); print(arm, "persist_k", [round(x, 2) for x in r["persist_k"]], "sens_k", [round(x, 2) for x in r["sens_k"]], "true_left_win", round(r["true_left_win"], 3), flush=True)
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print("saved", arm, round(time.time() - t_arm), "s", flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-1500:], flush=True)
        if QUICK: raise
print("done", flush=True)
