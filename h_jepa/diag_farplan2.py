"""Dec 5 (b): the first top-level plan on the real evaluation tasks with the planner's REAL settings, and how landing depends on the
number of starting plans.  CPU only.  Nothing is trained; the evaluation trips are only read (start = first state, goal = last boundary).
Settings copied from the evaluation configs: AdamW lr 0.1, 90 steps, no noise, start = queue mean (sample 0) and mean + N(0, queue std),
codes clipped to the queue's 2nd-98th percentile box, terminal cost only, length input 2, K = planner horizon (ant 9, fourroom 12).
Hypothesis under test: the cost (state-space distance to the goal) is flat except near the goal, so the search lands only if one of
the starting plans already ends near the goal; the length loss widens how far the starting plans move.
Per model and per number of starting plans S:
  arrive      share of tasks whose chosen plan ends within 30% of the way (state space)
  init_any    share of tasks where at least one STARTING plan (before any step) already ends within 30%
  init_frac   share of starting plans that end within 30%
  init_step   imagined position step of the starting plans / the expert's step (median)
  init_net    imagined position move of the starting plans / start-to-goal distance (median)
  plan_step, plan_net   the same for the chosen plan
  gain_only   share of tasks that land although no starting plan was within 30% (what the gradient steps add)
Variants: s<S> for S in FP2_S (default 16,64,200,800) | box2_s<S>: queue box and start from length-2 codes only (variable-length models)
Usage: diag_farplan2.py <env> <tag> <arm> ...   (FP2_QUICK=1: 4 tasks, 3 steps)"""
import json, os, sys, time, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0)
CF = {"ant": ("l1_val.pt", "visual_antmaze_medium_stitch_val.h5", 9, 200), "fourroom": ("fourroom_l1_val.pt", "fourroom_tp35_d1_val.h5", 12, 800)}[env]; KP, S_REAL = CF[2], CF[3]
QUICK = bool(int(os.environ.get("FP2_QUICK", 0))); STEPS = 3 if QUICK else 90; LR = 0.1; NSEG = 4
SS = [int(x) for x in os.environ.get("FP2_S", "16:64:200:800").replace(",", ":").split(":")]; CHUNK = int(os.environ.get("FP2_CHUNK", 6000))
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
ec = Cache(f"{H}/l3cache/evaltraj_{env}_l1.pt", "cpu"); fe = h5py.File(f"{H}/evaltraj_{env}.h5", "r"); XYE = torch.tensor(fe["xy"][:], dtype=torch.float32); EOFF = fe["ep_offset"][:]; ELEN = fe["ep_len"][:]
tasks = sorted(ec.eps); tasks = tasks[:4] if QUICK else tasks
out = f"{H}/results/diag/farplan2_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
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
        Wp = torch.linalg.solve(Xs.T @ Xs + 10.0 * torch.eye(Xs.shape[1]), Xs.T @ Y); pos = lambda h: torch.cat([(h - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ Wp
        codes2 = aP.reshape(-1, A)
        Hs, XYs = [], []
        for e in tasks:
            T = ec.T2[e]; n = (T - 1) // 2; emb, act = ec.episode(e)
            with torch.no_grad(): h, _, _ = segment_states_and_actions(j, emb[None, : 2 * n + 1], act[None, : 2 * n + 1], torch.full((1, n), 2, dtype=torch.long), d_max)
            fs = int(ELEN[e]) // T; Hs.append(h[0].float()); XYs.append(XYE[torch.as_tensor(int(EOFF[e]) + 2 * np.arange(n + 1) * fs)])
        nt = len(tasks); h0 = torch.stack([h[0] for h in Hs]); g = torch.stack([h[-1] for h in Hs]); d0sq = ((h0 - g) ** 2).sum(-1).clamp_min(1e-9)
        xy0 = torch.stack([x[0] for x in XYs]); gxy = torch.stack([x[-1] for x in XYs]); ns = torch.tensor([len(x) - 1 for x in XYs])
        true_step = torch.stack([(x[1:] - x[:-1]).norm(dim=-1).sum() for x in XYs]) / ns; dxy0 = (gxy - xy0).norm(dim=-1).clamp_min(0.25 * float(true_step.median()))
        q = getattr(j, "latent_action_queue", None); q = q.detach().float() if (torch.is_tensor(q) and q.numel() > 0) else codes2
        BOX = {"q": (q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)),
               "len2": (codes2.mean(0), codes2.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(codes2, 0.02, dim=0), torch.quantile(codes2, 0.98, dim=0))}
        r = {"tasks": [int(e) for e in tasks], "d_max": d_max, "queue_n": int(q.shape[0]), "S_real": S_REAL, "K": KP}
        def geo(W, ix):                                                       # (b, K, D) -> per-plan step and net move in position units
            wx = pos(W); path = torch.cat([xy0[ix][:, None], wx], 1)
            return (path[:, 1:] - path[:, :-1]).norm(dim=-1).mean(1) / true_step[ix], (wx[:, -1] - xy0[ix]).norm(dim=-1) / dxy0[ix]
        def search(S, box):
            mean_, std_, lo_, hi_ = BOX[box]; per = max(1, CHUNK // S); res = {k: [] for k in ("left", "init_min", "init_frac", "init_step", "init_net", "plan_step", "plan_net")}
            for c0 in range(0, nt, per):
                ix = torch.arange(c0, min(nt, c0 + per)); b = len(ix); gen = torch.Generator().manual_seed(1000 + c0)
                base = mean_.view(1, 1, 1, -1).expand(b, S, KP, A).clone(); noise = torch.randn(b, S, KP, A, generator=gen) * std_; noise[:, 0] = 0
                a = (base + noise).clamp(lo_, hi_).reshape(b * S, KP, A).requires_grad_(True); opt = torch.optim.AdamW([a], lr=LR)
                hh, gg, dd = h0[ix].repeat_interleave(S, 0), g[ix].repeat_interleave(S, 0), d0sq[ix].repeat_interleave(S, 0)
                for it in range(STEPS):
                    W = rollout(hh, a); c = ((W[:, -1] - gg) ** 2).sum(-1) / dd
                    if it == 0:
                        with torch.no_grad():
                            cv = c.view(b, S); res["init_min"] += cv.min(1).values.sqrt().tolist(); res["init_frac"] += (cv < 0.09).float().mean(1).tolist()
                            stp, net = geo(W.detach(), ix.repeat_interleave(S)); res["init_step"] += stp.view(b, S).median(1).values.tolist(); res["init_net"] += net.view(b, S).median(1).values.tolist()
                    opt.zero_grad(); c.sum().backward(); opt.step()
                    with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo_), hi_))
                with torch.no_grad():
                    W = rollout(hh, a); cv = (((W[:, -1] - gg) ** 2).sum(-1) / dd).view(b, S); bi = cv.argmin(1)
                    res["left"] += cv.min(1).values.sqrt().tolist(); Wb = W.view(b, S, KP, -1)[torch.arange(b), bi]; stp, net = geo(Wb, ix)
                    res["plan_step"] += stp.tolist(); res["plan_net"] += net.tolist()
            L, I = torch.tensor(res["left"]), torch.tensor(res["init_min"])
            medv = {"arrive": float((L < 0.3).float().mean()), "init_any": float((I < 0.3).float().mean()), "init_frac": float(np.mean(res["init_frac"])),
                    "gain_only": float(((L < 0.3) & (I >= 0.3)).float().mean()), "left": md(L), "init_min": md(I),
                    "init_step": md(res["init_step"]), "init_net": md(res["init_net"]), "plan_step": md(res["plan_step"]), "plan_net": md(res["plan_net"])}
            return medv, res
        for S in SS:
            for box in (["q", "len2"] if d_max >= 3 else ["q"]):
                if box == "len2" and S not in (S_REAL, max(SS)): continue
                t0 = time.time(); medv, res = search(S, box); medv["sec"] = time.time() - t0; name = ("box2_" if box == "len2" else "") + "s%d" % S
                r[name] = {"med": medv, "per_task": res}; print(arm, name, {k: round(v, 3) for k, v in medv.items()}, flush=True)
                r["sec"] = time.time() - t_arm; rep[arm] = r; json.dump(rep, open(out, "w"), indent=1)
        print("saved", arm, round(time.time() - t_arm), "s", flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-1500:], flush=True)
print("done", flush=True)
