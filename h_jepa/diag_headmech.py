"""Nov 29: HOW does the length head give reach?  AntMaze, far windows (top 10 percent net displacement over 4 steps), 4-action search.
Per model:  len_r2   how well a linear read-out of the 4-number code gives the segment length (codes of length 1, 2, 3 from other episodes)
  A   the standard search (box from real length-2 codes): reach (goal distance left / start distance), waypoints off true positions, and the
      DECODED LENGTH of the codes the search chose (median, 10th-90th percentile), and the position move per action / typical real move
  A2  the same with the box from codes of all three lengths (what the planner's stored queue holds)
  C   the search with the decoded length of every code held at 2 (projection after every step): if reach is lost, the length direction is the knob
  E   a real length-2 code shifted along the length direction by d length units, duration input held at 2: imagined position move / typical move
Usage: diag_headmech.py <tag> <arm> ..."""
import json, os, sys, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, tag, arms = "ant", sys.argv[1], sys.argv[2:]; torch.manual_seed(0); NSEG = 4; N = int(os.environ.get("WP_N", 128)); S = 16
CF = {"ant": ("l1_val.pt", "visual_antmaze_medium_stitch_val.h5", 9), "fourroom": ("fourroom_l1_val.pt", "fourroom_tp35_d1_val.h5", 12)}[env]; KP = CF[2]
vc = Cache(f"{H}/l3cache/{CF[0]}", "cpu"); f = h5py.File(f"{H}/{CF[1]}", "r"); XY = torch.tensor(f["xy"][:], dtype=torch.float32); EP_OFF = f["ep_offset"][:]; EP_LEN = f["ep_len"][:]
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[:3000]; n_test = max(8, len(eps) // 3); test_eps, pool_eps = eps[:n_test], eps[n_test:]
def items(ep_list, per_ep, cap):
    out = []
    for e in ep_list:
        ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(per_ep, len(ks)), replace=False): out.append((e, int(k)))
    rng.shuffle(out); out = out[:cap]; return out
def xy_of(it):                                                                           # (n, NSEG + 1, 2) true positions at the boundaries
    o = []
    for e, k in it:
        fs = EP_LEN[e] // vc.T2[e]; o.append(XY[torch.as_tensor(EP_OFF[e] + (k + 2 * np.arange(NSEG + 1)) * fs)])
    return torch.stack(o)
cand = items(test_eps, 12, 60000); xyC = xy_of(cand); net = (xyC[:, 4] - xyC[:, 0]).norm(dim=-1); order = torch.argsort(net); nC = len(cand)
far_ix = order[int(0.9 * nC):]; far_ix = far_ix[torch.randperm(len(far_ix))[:N]]; typ_ix = order[int(0.4 * nC):int(0.6 * nC)]; typ_ix = typ_ix[torch.randperm(len(typ_ix))[:N]]
SETS = {"far": [cand[i] for i in far_ix.tolist()], "typical": [cand[i] for i in typ_ix.tolist()]}
it_pool = items(pool_eps, max(1, int(np.ceil(4096 / len(pool_eps)))), 4096)
st = lambda it: torch.as_tensor([vc.off[e] + k for e, k in it], dtype=torch.long); xyP = xy_of(it_pool)
print("net xy displacement over 4 steps: far median", float(net[far_ix].median()), "typical median", float(net[typ_ix].median()), "candidates", nC, flush=True)
out = f"{H}/results/diag/headmech_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        for p in m.parameters(): p.requires_grad_(False)
        dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
        def step(h, a):
            e_ = j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur_emb)[:, 0]
            return e_ if not fact else j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), e_[:, None])[:, 0]
        def encode(s_):
            e2, a2 = vc.span(s_, 2 * NSEG + 2)
            with torch.no_grad(): h, _, lat = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max)
            return h.float(), lat.float()
        hP, aP = encode(st(it_pool)); X = hP.reshape(-1, hP.shape[-1]); Y = xyP.reshape(-1, 2); mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1)
        A_ = Xs.T @ Xs + 10.0 * torch.eye(Xs.shape[1]); Wp = torch.linalg.solve(A_, Xs.T @ Y)
        pos = lambda h: torch.cat([(h - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ Wp
        codes = aP.reshape(-1, aP.shape[-1]); lo, hi = codes.quantile(0.02, 0), codes.quantile(0.98, 0); md = lambda v: float(v.median()); r = {}
        byL = {}
        for L in (1, 2, 3):
            if L > d_max: continue
            e2, a2 = vc.span(st(it_pool[:2048]), 2 * NSEG + 2)
            with torch.no_grad(): _, _, latL = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], 3), L, dtype=torch.long), d_max)
            byL[L] = latL.float().reshape(-1, latL.shape[-1])
        Xc = torch.cat(list(byL.values())); yc = torch.cat([torch.full((len(v),), float(L)) for L, v in byL.items()]); Xm = Xc.mean(0)
        if len(byL) > 1:
            sol = torch.linalg.lstsq(torch.cat([Xc - Xm, torch.ones(len(Xc), 1)], 1), yc[:, None]).solution[:, 0]; w, b0 = sol[:-1], float(sol[-1])
            dec = lambda a_: (a_ - Xm) @ w + b0; r["len_r2"] = float(1 - ((dec(Xc) - yc) ** 2).sum() / ((yc - yc.mean()) ** 2).sum())
        else: w, dec = None, None; r["len_r2"] = None
        lo2, hi2 = Xc.quantile(0.02, 0), Xc.quantile(0.98, 0); r["box_width_len2"] = [float(x) for x in (hi - lo)]; r["box_width_all"] = [float(x) for x in (hi2 - lo2)]
        its = SETS["far"]; hT, aT = encode(st(its)); xyT = xy_of(its); n = hT.shape[0]; ix = torch.arange(n); h0 = hT[:, 0]; g = hT[:, 4]; gxy = xyT[:, 4]
        mv = (xyT[:, 1:5] - xyT[:, :4]).norm(dim=-1); typ = float(mv.median()); d0l = (h0 - g).norm(dim=-1).clamp_min(1e-6)
        def rollout(a_):
            hs, cur = [], h0.repeat_interleave(a_.shape[0] // n, 0)
            for k in range(a_.shape[1]): cur = step(cur, a_[:, k]); hs.append(cur)
            return torch.stack(hs, 1)
        def search(K, lo_, hi_, hold=False):
            d0 = ((h0 - g) ** 2).sum(-1); d0 = torch.maximum(d0, 0.25 * d0.median()); gen = torch.Generator().manual_seed(0)
            a = (lo_ + (hi_ - lo_) * torch.rand(n * S, K, codes.shape[1], generator=gen))
            def proj(a_): return a_ - ((dec(a_) - 2.0) / (w @ w))[..., None] * w
            if hold: a = proj(a)
            a = a.requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.1); gg = g.repeat_interleave(S, 0); dd = d0.repeat_interleave(S, 0)
            for _ in range(90):
                c = ((rollout(a)[:, -1] - gg) ** 2).sum(-1) / dd; opt.zero_grad(); c.sum().backward(); opt.step()
                with torch.no_grad():
                    a.copy_(torch.minimum(torch.maximum(a, lo_), hi_))
                    if hold: a.copy_(proj(a))
            with torch.no_grad(): wv = rollout(a); c = (((wv[:, -1] - gg) ** 2).sum(-1) / dd).view(n, S); bi = c.argmin(1); return wv.view(n, S, K, -1)[ix, bi], a.detach().view(n, S, K, -1)[ix, bi]
        def report(wv, ab):
            wx = pos(wv); path = torch.cat([xyT[:, :1], wx], 1); q = {"reach_lat": md((wv[:, -1] - g).norm(dim=-1) / d0l), "way_xy": md((wx[:, :3] - xyT[:, 1:4]).norm(dim=-1).mean(1) / typ),
                 "step_xy": md((path[:, 1:] - path[:, :-1]).norm(dim=-1).mean(1) / typ), "code_nn": md(torch.cdist(ab.reshape(-1, ab.shape[-1]), Xc).min(1).values / torch.cdist(Xc[:512], Xc[512:]).min(1).values.median())}
            if dec is not None: dl = dec(ab.reshape(-1, ab.shape[-1])); q["decoded_len"] = [float(dl.quantile(x)) for x in (0.1, 0.5, 0.9)]
            return q
        r["typical_xy_move"] = typ; r["A"] = report(*search(4, lo, hi)); r["A2"] = report(*search(4, lo2, hi2))
        if dec is not None: r["C"] = report(*search(4, lo, hi, hold=True))
        with torch.no_grad():
            wr = rollout(aT[:, :4]); r["real"] = report(wr, aT[:, :4])
            if dec is not None:
                r["E"] = {}
                for d_ in (-1.0, 0.0, 1.0, 2.0, 4.0):
                    a1 = aT[:, 0] + d_ * w / (w @ w); p1 = pos(step(h0, a1)); real_dir = (xyT[:, 1] - xyT[:, 0]); rn = real_dir.norm(dim=-1).clamp_min(1e-6); mvv = p1 - xyT[:, 0]
                    r["E"][str(d_)] = {"move": md(mvv.norm(dim=-1) / typ), "along_real": md((mvv * real_dir).sum(-1) / rn / typ)}
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print("saved", arm, json.dumps(r)[:1500], flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-600:], flush=True)
print("done", flush=True)
