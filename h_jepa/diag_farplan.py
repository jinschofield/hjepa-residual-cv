"""Dec 5: the first top-level plan on the REAL evaluation tasks, offline, in POSITION units.  CPU only.
Question: when the plan "does not arrive", is it physically too short, or does it end at the right place in the wrong state?

Nothing is trained on the evaluation trips.  They are only read: start = first state of the expert trip, goal = its last
segment boundary.  The position read-out (ridge, level-2 state -> xy) is fitted on held-out TRAINING data.
The search copies the planner: codes start at the mean of the model's stored action queue (sample 0) or mean + noise * its spread,
AdamW lr 0.075, 90 steps, noise 0.01 per step, codes clipped to the queue's 2nd-98th percentile box, terminal cost only,
length input held at 2.  K = the planner's horizon (ant 9, fourroom 12).

Per model, per task (medians printed, per-task lists saved):
  lat_left   distance from the imagined end to the goal / start distance, in the model's state space      (the logged measure)
  xy_left    the same in position units                                  0 = the plan physically ends at the goal
  xy_net     net position move of the plan / start-to-goal distance      < 1 = the plan is physically short
  xy_along   the part of that move along the start-to-goal direction
  xy_path    position path length of the plan / the expert's path length
  step_xy    mean imagined position step / the expert's mean step over the same time (2 lower-level steps)
  rest_left  share left of the state-space distance that the position read-out does NOT explain (pose and the rest)
  w1_prog    share of the start-to-goal position distance that the first waypoint removes
Variants:  plan (as the planner) | strong (3x the steps) | oracle (starts from the expert's own codes) | long (K + 5 actions)
           short (K - 4) | real (the expert's codes rolled out, no search) | fd1, fd3 (length input 1 or 3) | box2 (box and
           start from length-2 codes only; variable-length models)
Usage: diag_farplan.py <env> <tag> <arm> ...      (FP_QUICK=1: a few tasks and steps, to test the code)"""
import json, os, sys, time, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0)
CF = {"ant": ("l1_val.pt", "visual_antmaze_medium_stitch_val.h5", 9), "fourroom": ("fourroom_l1_val.pt", "fourroom_tp35_d1_val.h5", 12)}[env]; KP = CF[2]
QUICK = bool(int(os.environ.get("FP_QUICK", 0))); S = int(os.environ.get("FP_S", 4 if QUICK else 16)); STEPS = int(os.environ.get("FP_STEPS", 5 if QUICK else 90)); NSEG = 4

# ---- held-out training data: the pool for the position read-out and for length-2 codes
vc = Cache(f"{H}/l3cache/{CF[0]}", "cpu"); f = h5py.File(f"{H}/{CF[1]}", "r"); XY = torch.tensor(f["xy"][:], dtype=torch.float32); EP_OFF = f["ep_offset"][:]; EP_LEN = f["ep_len"][:]
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[:3000]
def items(ep_list, per_ep, cap):
    out = []
    for e in ep_list:
        ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(per_ep, len(ks)), replace=False): out.append((e, int(k)))
    rng.shuffle(out); return out[:cap]
def xy_of(it):
    o = []
    for e, k in it:
        fs = EP_LEN[e] // vc.T2[e]; o.append(XY[torch.as_tensor(EP_OFF[e] + (k + 2 * np.arange(NSEG + 1)) * fs)])
    return torch.stack(o)
it_pool = items(eps, max(1, int(np.ceil(4096 / len(eps)))), 600 if QUICK else 4096); xyP = xy_of(it_pool)
st = lambda it: torch.as_tensor([vc.off[e] + k for e, k in it], dtype=torch.long)

# ---- the evaluation trips (read only)
ec = Cache(f"{H}/l3cache/evaltraj_{env}_l1.pt", "cpu"); fe = h5py.File(f"{H}/evaltraj_{env}.h5", "r"); XYE = torch.tensor(fe["xy"][:], dtype=torch.float32); EOFF = fe["ep_offset"][:]; ELEN = fe["ep_len"][:]
tasks = sorted(ec.eps); tasks = tasks[:6] if QUICK else tasks
print("tasks", len(tasks), "lower-level steps per trip", [ec.T2[e] for e in tasks][:12], "env steps", [int(ELEN[e]) for e in tasks][:12], flush=True)
out = f"{H}/results/diag/farplan_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(torch.as_tensor(v).float().median())

for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    try:
        t_arm = time.time()
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        for p in m.parameters(): p.requires_grad_(False)
        demb = lambda dv: j.dur_embed(torch.full((1, 1, 1), float(dv) / d_max)).float()
        def step(h, a, de, dv):
            e_ = j.predict(h[:, None], j.action_embed(a[:, None]).float() + de)[:, 0]
            return e_ if not fact else j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), float(dv)), e_[:, None])[:, 0]
        def rollout(h_, a_, dv=2):
            de = demb(dv); hs, cur = [], h_
            for k in range(a_.shape[1]): cur = step(cur, a_[:, k], de, dv); hs.append(cur)
            return torch.stack(hs, 1)
        # position read-out from held-out training windows
        e2, a2 = vc.span(st(it_pool), 2 * NSEG + 2)
        with torch.no_grad(): hP, _, aP = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max)
        hP, aP = hP.float(), aP.float(); Dl = hP.shape[-1]; A = aP.shape[-1]
        X = hP.reshape(-1, Dl); Y = xyP.reshape(-1, 2); mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1)
        ntr = int(0.8 * len(Xs)); Wp = torch.linalg.solve(Xs[:ntr].T @ Xs[:ntr] + 10.0 * torch.eye(Xs.shape[1]), Xs[:ntr].T @ Y[:ntr])
        pos = lambda h: torch.cat([(h - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ Wp
        r2_val = float(1 - ((Xs[ntr:] @ Wp - Y[ntr:]) ** 2).sum() / ((Y[ntr:] - Y[ntr:].mean(0)) ** 2).sum())
        Q, _ = torch.linalg.qr(Wp[:-1])                                                       # the 2 state-space directions the read-out uses
        codes2 = aP.reshape(-1, A)
        # the evaluation trips in this model's state space
        Hs, Ls, XYs = [], [], []
        for e in tasks:
            T = ec.T2[e]; n = (T - 1) // 2; emb, act = ec.episode(e)
            with torch.no_grad(): h, _, lat = segment_states_and_actions(j, emb[None, : 2 * n + 1], act[None, : 2 * n + 1], torch.full((1, n), 2, dtype=torch.long), d_max)
            fs = int(ELEN[e]) // T; Hs.append(h[0].float()); Ls.append(lat[0].float()); XYs.append(XYE[torch.as_tensor(int(EOFF[e]) + 2 * np.arange(n + 1) * fs)])
        nt = len(tasks); ns = torch.tensor([len(l) for l in Ls]); h0 = torch.stack([h[0] for h in Hs]); g = torch.stack([h[-1] for h in Hs])
        xy0 = torch.stack([x[0] for x in XYs]); gxy = torch.stack([x[-1] for x in XYs]); d0l = (h0 - g).norm(dim=-1).clamp_min(1e-6); d0sq = d0l ** 2
        true_len = torch.stack([(x[1:] - x[:-1]).norm(dim=-1).sum() for x in XYs]); true_step = true_len / ns; dxy0 = (gxy - xy0).norm(dim=-1).clamp_min(0.25 * float(true_step.median()))
        rest = lambda d: (d / sd) - ((d / sd) @ Q) @ Q.T
        probe_err = torch.cat([(pos(h) - x).norm(dim=-1) for h, x in zip(Hs, XYs)])
        r = {"tasks": [int(e) for e in tasks], "n_seg": ns.tolist(), "d_max": d_max, "probe_r2_val": r2_val, "probe_err_eval_over_step": md(probe_err) / float(true_step.median()),
             "expert_step_xy": float(true_step.median()), "train_step_xy": md((xyP[:, 1:] - xyP[:, :-1]).norm(dim=-1)), "start_goal_xy": md(dxy0), "expert_path_over_direct": md(true_len / dxy0)}
        # geometry along the expert trip: how the state-space distance grows with position distance
        geo = {}
        for k in (1, 2, 3, 4):
            ok = ns > k
            geo[f"from_start_{k}"] = md(torch.stack([(Hs[i][k] - Hs[i][0]).norm() / d0l[i] for i in range(nt) if ok[i]]))
            geo[f"to_goal_{k}"] = md(torch.stack([(Hs[i][-1 - k] - Hs[i][-1]).norm() / d0l[i] for i in range(nt) if ok[i]]))
            geo[f"xy_to_goal_{k}"] = md(torch.stack([(XYs[i][-1 - k] - XYs[i][-1]).norm() / dxy0[i] for i in range(nt) if ok[i]]))
        r["geometry"] = geo
        # the model's stored action queue: the planner's start and clip box
        q = getattr(j, "latent_action_queue", None); q = q.detach().float() if (torch.is_tensor(q) and q.numel() > 0) else codes2
        qmean, qstd = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4); qlo, qhi = torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
        m2, s2 = codes2.mean(0), codes2.std(0, unbiased=False).clamp_min(1e-4); lo2, hi2 = torch.quantile(codes2, 0.02, dim=0), torch.quantile(codes2, 0.98, dim=0)
        r["queue_n"] = int(q.shape[0]); r["queue_box_width"] = [float(x) for x in (qhi - qlo)]; r["len2_box_width"] = [float(x) for x in (hi2 - lo2)]
        def measure(W, idx):
            """W (b, K, D) imagined plan states of the tasks idx -> per-task measures (lists)."""
            end = W[:, -1]; wx = pos(W); ex = wx[:, -1]; G_, X0, GX, D0 = g[idx], xy0[idx], gxy[idx], dxy0[idx]
            path = torch.cat([X0[:, None], wx], 1); seg = (path[:, 1:] - path[:, :-1]).norm(dim=-1); near = (wx - GX[:, None]).norm(dim=-1)
            o = {"lat_left": (end - G_).norm(dim=-1) / d0l[idx], "xy_left": (ex - GX).norm(dim=-1) / D0, "xy_net": (ex - X0).norm(dim=-1) / D0,
                 "xy_along": ((ex - X0) * (GX - X0)).sum(-1) / D0 ** 2, "xy_path": seg.sum(1) / true_len[idx], "step_xy": seg.mean(1) / true_step[idx],
                 "rest_left": rest(end - G_).norm(dim=-1) / rest(h0[idx] - G_).norm(dim=-1).clamp_min(1e-6), "w1_prog": (D0 - near[:, 0]) / D0,
                 "closest_xy": near.min(1).values / D0, "closest_k": (near.argmin(1) + 1).float()}
            return {k: [float(x) for x in v] for k, v in o.items()}
        def search(K, dv=2, steps=STEPS, init=None, lo_=qlo, hi_=qhi, mean_=qmean, std_=qstd, seed=0):
            gen = torch.Generator().manual_seed(seed); base = mean_.view(1, 1, 1, -1).expand(nt, S, K, A).clone()
            noise = torch.randn(nt, S, K, A, generator=gen) * std_
            if init is not None:
                for i, c in enumerate(init): base[i, :, : min(len(c), K)] = c[:K]
                noise = noise * 0.05
            noise[:, 0] = 0
            a = (base + noise).reshape(nt * S, K, A).requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.075)
            hh, gg, dd = h0.repeat_interleave(S, 0), g.repeat_interleave(S, 0), d0sq.repeat_interleave(S, 0); stat = {}
            for it in range(steps):
                c = ((rollout(hh, a, dv)[:, -1] - gg) ** 2).sum(-1) / dd; opt.zero_grad(); c.sum().backward()
                if it == 0: stat = {"cost0": md(c.detach().view(nt, S)[:, 0].sqrt()), "grad0": md((a.grad.view(nt, S, K, A)[:, 0] * std_).flatten(1).norm(dim=-1))}
                opt.step()
                with torch.no_grad():
                    a.add_(torch.randn(a.shape, generator=gen) * 0.01); a.copy_(torch.minimum(torch.maximum(a, lo_), hi_))
            with torch.no_grad():
                W = rollout(hh, a, dv); c = (((W[:, -1] - gg) ** 2).sum(-1) / dd).view(nt, S); bi = c.argmin(1); ix = torch.arange(nt)
                return W.view(nt, S, K, -1)[ix, bi], a.detach().view(nt, S, K, A)[ix, bi], stat
        def run(name, **kw):
            t0 = time.time(); W, ab, stat = search(**kw); o = measure(W, torch.arange(nt)); medv = {k: md(v) for k, v in o.items()}
            medv["arrive"] = float((torch.tensor(o["lat_left"]) < 0.3).float().mean()); medv["xy_arrive"] = float((torch.tensor(o["xy_left"]) < 0.3).float().mean())
            medv["code_out_len2"] = float(((ab < lo2) | (ab > hi2)).float().mean()); medv.update(stat); medv["sec"] = time.time() - t0
            r[name] = {"med": medv, "per_task": o}; print(arm, name, {k: round(v, 3) for k, v in medv.items()}, flush=True)
        # the expert's own codes rolled out (no search)
        acc = {}
        with torch.no_grad():
            for i in range(nt):
                o = measure(rollout(h0[i : i + 1], Ls[i][None]), torch.tensor([i]))
                for k, v in o.items(): acc.setdefault(k, []).append(v[0])
        medr = {k: md(v) for k, v in acc.items()}; medr["arrive"] = float((torch.tensor(acc["lat_left"]) < 0.3).float().mean())
        medr["code_out_queue"] = float(torch.cat([((l < qlo) | (l > qhi)).float().flatten() for l in Ls]).mean())
        r["real"] = {"med": medr, "per_task": acc}; print(arm, "real", {k: round(v, 3) for k, v in medr.items()}, flush=True)
        run("plan", K=KP); run("oracle", K=KP, init=Ls); run("long", K=KP + 5); run("short", K=max(3, KP - 4)); run("strong", K=KP, steps=3 * STEPS)
        if d_max >= 3:
            run("fd1", K=KP, dv=1); run("fd3", K=KP, dv=3); run("box2", K=KP, lo_=lo2, hi_=hi2, mean_=m2, std_=s2)
        r["sec"] = time.time() - t_arm; rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print("saved", arm, round(r["sec"]), "s", flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-1500:], flush=True)
print("done", flush=True)
