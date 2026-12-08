"""Dec 5 (c): CAUSAL test of the flat goal distance.  CPU only.  Nothing is trained; the evaluation trips are only read.
The first top-level plan on the 50 real tasks, with the planner's real settings INCLUDING its early stop (GradientSolver defaults:
min_its 30, patience 5, relative improvement 1e-2, per task, on the best cost over the starting plans), S = the evaluation's
num_samples (ant 200, fourroom 800), AdamW lr 0.1, 90 steps at most, no noise, start = queue mean + N(0, queue std), queue box clip,
length input 2, K = planner horizon.  Only the SCORE changes between variants:
  lat     the planner's own score: squared state-space distance of the plan's end to the goal / at the start
  pos     a score that keeps measuring distance at range: squared distance between the POSITIONS read out (linear ridge read-out fitted
          on held-out training states, R2 about 0.99) of the plan's end and of the goal / at the start.  It uses only what the model's
          own state already holds.
  latpos  lat + pos
Per variant: arrive (state space, < 30% of the way left), xy_arrive (position, < 30% left), steps run, plan_net (position move /
start-to-goal distance), per task.  If the flat distance is responsible for plans that do not arrive, pos and latpos raise arrival
of the plain model; the gap to the length-loss model shows how much of the same problem the length loss fixes.
Usage: diag_farplan3.py <env> <tag> <arm> ...   (FP3_QUICK=1: 4 tasks, 8 starting plans, errors are raised)"""
import json, os, sys, time, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0)
CF = {"ant": ("l1_val.pt", "visual_antmaze_medium_stitch_val.h5", 9, 200), "fourroom": ("fourroom_l1_val.pt", "fourroom_tp35_d1_val.h5", 12, 800)}[env]; KP = CF[2]
QUICK = bool(int(os.environ.get("FP3_QUICK", 0))); S = 8 if QUICK else CF[3]; STEPS = 90; LR = 0.1; NSEG = 4; MIN_ITS, PATIENCE, REL = 30, 5, 1e-2
CHUNK = int(os.environ.get("FP3_CHUNK", 6000)); VARIANTS = os.environ.get("FP3_VARIANTS", "lat:pos:latpos").split(":")
vc = Cache(f"{H}/l3cache/{CF[0]}", "cpu"); f = h5py.File(f"{H}/{CF[1]}", "r"); XY = torch.tensor(f["xy"][:], dtype=torch.float32); EP_OFF = f["ep_offset"][:]; EP_LEN = f["ep_len"][:]
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[:3000]
def items(ep_list, per_ep, cap):
    out = []
    for e in ep_list:
        ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(per_ep, len(ks)), replace=False): out.append((e, int(k)))
    rng.shuffle(out); return out[:cap]
def xy_of(it):
    return torch.stack([XY[torch.as_tensor(EP_OFF[e] + (k + 2 * np.arange(NSEG + 1)) * (EP_LEN[e] // vc.T2[e]))] for e, k in it])
it_pool = items(eps, max(1, int(np.ceil(4096 / len(eps)))), 600 if QUICK else 4096); xyP = xy_of(it_pool)
st = lambda it: torch.as_tensor([vc.off[e] + k for e, k in it], dtype=torch.long)
ec = Cache(f"{H}/l3cache/evaltraj_{env}_l1.pt", "cpu"); fe = h5py.File(f"{H}/evaltraj_{env}.h5", "r"); XYE = torch.tensor(fe["xy"][:], dtype=torch.float32); EOFF = fe["ep_offset"][:]; ELEN = fe["ep_len"][:]
tasks = sorted(ec.eps); tasks = tasks[:4] if QUICK else tasks
out = f"{H}/results/diag/farplan3_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(torch.as_tensor(v).float().median())
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    try:
        t_arm = time.time()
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
        e2, a2 = vc.span(st(it_pool), 2 * NSEG + 2)
        with torch.no_grad(): hP, _, aP = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max)
        hP, aP = hP.float(), aP.float(); A = aP.shape[-1]
        X = hP.reshape(-1, hP.shape[-1]); Y = xyP.reshape(-1, 2); mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1)
        ntr = int(0.8 * len(Xs)); Wp = torch.linalg.solve(Xs[:ntr].T @ Xs[:ntr] + 10.0 * torch.eye(Xs.shape[1]), Xs[:ntr].T @ Y[:ntr])
        r2 = float(1 - ((Xs[ntr:] @ Wp - Y[ntr:]) ** 2).sum() / ((Y[ntr:] - Y[ntr:].mean(0)) ** 2).sum())
        pos = lambda h: torch.cat([(h - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ Wp
        Hs, XYs = [], []
        for e in tasks:
            T = ec.T2[e]; n = (T - 1) // 2; emb, act = ec.episode(e)
            with torch.no_grad(): h, _, _ = segment_states_and_actions(j, emb[None, : 2 * n + 1], act[None, : 2 * n + 1], torch.full((1, n), 2, dtype=torch.long), d_max)
            Hs.append(h[0].float()); XYs.append(XYE[torch.as_tensor(int(EOFF[e]) + 2 * np.arange(n + 1) * (int(ELEN[e]) // T))])
        nt = len(tasks); h0 = torch.stack([h[0] for h in Hs]); g = torch.stack([h[-1] for h in Hs]); d0sq = ((h0 - g) ** 2).sum(-1).clamp_min(1e-9)
        xy0 = torch.stack([x[0] for x in XYs]); gxy = torch.stack([x[-1] for x in XYs]); ns = torch.tensor([len(x) - 1 for x in XYs])
        step_true = torch.stack([(x[1:] - x[:-1]).norm(dim=-1).sum() for x in XYs]) / ns; dxy0 = (gxy - xy0).norm(dim=-1).clamp_min(0.25 * float(step_true.median()))
        pg = pos(g); p0sq = ((pos(h0) - pg) ** 2).sum(-1).clamp_min(1e-9)          # the read-out goal, so 'pos' uses only the model's state
        q = getattr(j, "latent_action_queue", None); q = q.detach().float() if (torch.is_tensor(q) and q.numel() > 0) else aP.reshape(-1, A)
        qm, qs, lo, hi = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
        r = {"tasks": [int(e) for e in tasks], "S": S, "K": KP, "probe_r2_val": r2}
        for var in VARIANTS:
            t0 = time.time(); res = {k: [] for k in ("lat_left", "xy_left", "steps", "plan_net")}; per = max(1, CHUNK // S)
            for c0 in range(0, nt, per):
                ix = torch.arange(c0, min(nt, c0 + per)); b = len(ix); gen = torch.Generator().manual_seed(1000 + c0)
                noise = torch.randn(b, S, KP, A, generator=gen) * qs; noise[:, 0] = 0
                a = (qm.view(1, 1, 1, -1) + noise).clamp(lo, hi).reshape(b * S, KP, A).requires_grad_(True); opt = torch.optim.AdamW([a], lr=LR)
                hh, gg, dd = h0[ix].repeat_interleave(S, 0), g[ix].repeat_interleave(S, 0), d0sq[ix].repeat_interleave(S, 0)
                pgg, pdd = pg[ix].repeat_interleave(S, 0), p0sq[ix].repeat_interleave(S, 0)
                def cost(W):
                    cl = ((W[:, -1] - gg) ** 2).sum(-1) / dd; cp = ((pos(W[:, -1]) - pgg) ** 2).sum(-1) / pdd
                    return {"lat": cl, "pos": cp, "latpos": cl + cp}[var]
                best = torch.full((b,), float("inf")); stalled = torch.zeros(b, dtype=torch.long); done = torch.zeros(b, dtype=torch.bool)
                snap = a.detach().clone().view(b, S, KP, A); nrun = torch.full((b,), STEPS, dtype=torch.long)
                for step in range(STEPS):
                    c = cost(rollout(hh, a)); opt.zero_grad(); c.sum().backward(); opt.step()
                    with torch.no_grad():
                        a.copy_(torch.minimum(torch.maximum(a, lo), hi)); score = c.detach().view(b, S).min(1).values
                        imp = (best - score) > REL * best.abs().clamp_min(1e-12); imp = imp | ~torch.isfinite(best)
                        best = torch.where(imp & ~done, score, best); stalled = torch.where(imp, torch.zeros_like(stalled), stalled + 1)
                        stop = (~done) & (step + 1 >= MIN_ITS) & (stalled >= PATIENCE)
                        if stop.any():
                            snap[stop] = a.detach().view(b, S, KP, A)[stop]; nrun[stop] = step + 1; done |= stop
                        if bool(done.all()): break
                with torch.no_grad():
                    av = torch.where(done.view(b, 1, 1, 1), snap, a.detach().view(b, S, KP, A)).reshape(b * S, KP, A)
                    W = rollout(hh, av); cf = cost(W).view(b, S); bi = cf.argmin(1); Wb = W.view(b, S, KP, -1)[torch.arange(b), bi]
                    res["lat_left"] += (((Wb[:, -1] - g[ix]) ** 2).sum(-1) / d0sq[ix]).sqrt().tolist()
                    wx = pos(Wb); res["xy_left"] += ((wx[:, -1] - gxy[ix]).norm(dim=-1) / dxy0[ix]).tolist()
                    res["plan_net"] += ((wx[:, -1] - xy0[ix]).norm(dim=-1) / dxy0[ix]).tolist(); res["steps"] += nrun.tolist()
            L, Xl = torch.tensor(res["lat_left"]), torch.tensor(res["xy_left"])
            medv = {"arrive": float((L < 0.3).float().mean()), "xy_arrive": float((Xl < 0.3).float().mean()), "lat_left": md(L), "xy_left": md(Xl),
                    "steps": md(res["steps"]), "plan_net": md(res["plan_net"]), "sec": time.time() - t0}
            r[var] = {"med": medv, "per_task": res}; print(arm, var, {k: round(v, 3) for k, v in medv.items()}, flush=True)
            rep[arm] = r; json.dump(rep, open(out, "w"), indent=1)
        print("saved", arm, round(time.time() - t_arm), "s", flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-1500:], flush=True)
        if QUICK: raise
print("done", flush=True)
