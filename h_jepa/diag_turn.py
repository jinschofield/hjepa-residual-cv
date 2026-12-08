"""Dec 1: Push-T. Does the top-level model imagine the block TURNING as much as it really turns?  A ridge read-out of the block's position and
angle (as cos, sin) from the level-2 state, fitted on other training episodes, turns every imagined state into a block pose.
  one step   : from a true state with the real action, imagined turn against the real turn, binned by the size of the real turn
  8 steps    : the real 8 actions rolled out, and the planner's own 8-action search to the true state 8 ahead: imagined total turn against real
'read-out of true states' is the ceiling: the same read-out on the model's encoding of what really happened.
Usage: diag_turn.py <tag> <arm> ..."""
import json, os, sys, numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; tag, arms = sys.argv[1], sys.argv[2:]; torch.manual_seed(0); NSEG = 8; S = 16; DEG = 180 / np.pi
wrap = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
def dataset(split):
    vc = Cache(f"{H}/l3cache/pusht_l1_{split}.pt", "cpu"); f = h5py.File(f"{H}/pusht_expert_{split}.h5", "r"); return vc, torch.tensor(f["state"][:, :5], dtype=torch.float32), f["ep_offset"][:], f["ep_len"][:]
def items(vc, ep_list, per_ep, cap, rng):
    out = []
    for e in ep_list:
        ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
        if len(ks): out += [(e, int(k)) for k in rng.choice(ks, min(per_ep, len(ks)), replace=False)]
    rng.shuffle(out); return out[:cap]
def poses(vc, ST, OFF, LEN, it):                                                          # (n, NSEG + 1, 5): agent xy, block xy, block angle at the boundaries
    return torch.stack([ST[torch.as_tensor(OFF[e] + (k + 2 * np.arange(NSEG + 1)) * (LEN[e] // vc.T2[e]))] for e, k in it])
rng = np.random.default_rng(0); vt, STt, OFFt, LENt = dataset("train"); vv, STv, OFFv, LENv = dataset("val")
eps = [e for e in vt.eps if vt.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); pool_eps, tr_eps = eps[:3000], eps[3000:3400]
it_pool = items(vt, pool_eps, 2, 4096, rng); it_tr = items(vt, tr_eps, 1, 256, rng); it_va = items(vv, [e for e in vv.eps if vv.T2[e] >= 2 * NSEG + 2], 99, 256, rng)
pP, pTr, pVa = poses(vt, STt, OFFt, LENt, it_pool), poses(vt, STt, OFFt, LENt, it_tr), poses(vv, STv, OFFv, LENv, it_va)
seg = np.abs(wrap((pP[:, 1:, 4] - pP[:, :-1, 4]).numpy())) * DEG; tot = np.abs(wrap((pP[:, 1:, 4] - pP[:, :-1, 4]).numpy()).sum(1)) * DEG
print(f"data (training episodes): windows pool {len(it_pool)}, test-train {len(it_tr)}, test-val {len(it_va)} | block turn per top-level step (10 raw steps), degrees: median {np.median(seg):.1f}, 90th {np.percentile(seg, 90):.1f}, 99th {np.percentile(seg, 99):.1f}, share over 10 deg {100 * (seg > 10).mean():.0f}%, over 30 deg {100 * (seg > 30).mean():.1f}% | over 8 steps: median {np.median(tot):.0f}, share over 45 deg {100 * (tot > 45).mean():.0f}%, over 90 deg {100 * (tot > 90).mean():.0f}%", flush=True)
out = f"{H}/results/diag/turn_pusht_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
st = lambda vc, it: torch.as_tensor([vc.off[e] + k for e, k in it], dtype=torch.long)
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/pusht/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    for p in m.parameters(): p.requires_grad_(False)
    dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
    def step(h, a):
        e_ = j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur_emb)[:, 0]
        return e_ if not fact else j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), e_[:, None])[:, 0]
    def encode(vc, s_):
        e2, a2 = vc.span(s_, 2 * NSEG + 2)
        with torch.no_grad(): h, _, lat = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max)
        return h.float(), lat.float()
    hP, aP = encode(vt, st(vt, it_pool)); X = hP.reshape(-1, hP.shape[-1]); pp = pP.reshape(-1, 5)
    Y = torch.stack([pp[:, 2], pp[:, 3], 100 * torch.cos(pp[:, 4]), 100 * torch.sin(pp[:, 4])], 1); ym = Y.mean(0); mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1)], 1)
    Wp = torch.linalg.solve(Xs.T @ Xs + 10.0 * torch.eye(Xs.shape[1]), Xs.T @ (Y - ym))
    def pose(h): o = torch.cat([(h - mu) / sd, torch.ones(*h.shape[:-1], 1)], -1) @ Wp + ym; return o[..., :2], torch.atan2(o[..., 3], o[..., 2])
    codes = aP.reshape(-1, aP.shape[-1]); lo, hi = codes.quantile(0.02, 0), codes.quantile(0.98, 0); r = {}
    for name, vc, it, pT in [("train", vt, it_tr, pTr), ("val", vv, it_va, pVa)]:
        hT, aT = encode(vc, st(vc, it)); n = hT.shape[0]; ix = torch.arange(n); h0 = hT[:, 0]; ang = pT[..., 4].numpy(); real = wrap(np.diff(ang, axis=1)); q = {"n": int(n)}
        def rollout(a_):
            hs, cur = [], h0.repeat_interleave(a_.shape[0] // n, 0)
            for k in range(a_.shape[1]): cur = step(cur, a_[:, k]); hs.append(cur)
            return torch.stack(hs, 1)
        def search():
            g = hT[:, NSEG]; d0 = ((h0 - g) ** 2).sum(-1); d0 = torch.maximum(d0, 0.25 * d0.median()); gen = torch.Generator().manual_seed(0)
            a = (lo + (hi - lo) * torch.rand(n * S, NSEG, codes.shape[1], generator=gen)).requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.1); gg = g.repeat_interleave(S, 0); dd = d0.repeat_interleave(S, 0)
            for _ in range(90):
                c = ((rollout(a)[:, -1] - gg) ** 2).sum(-1) / dd; opt.zero_grad(); c.sum().backward(); opt.step()
                with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
            with torch.no_grad(): w = rollout(a); c = (((w[:, -1] - gg) ** 2).sum(-1) / dd).view(n, S); return w.view(n, S, NSEG, -1)[ix, c.argmin(1)], c.min(1).values
        with torch.no_grad():
            xyh, ah = pose(hT); ah = ah.numpy(); q["probe_angle_err_deg"] = float(np.median(np.abs(wrap(ah - ang))) * DEG); q["probe_block_xy_err"] = float((xyh - pT[..., 2:4]).norm(dim=-1).median())
            seen = wrap(np.diff(ah, axis=1))                                                                   # turn per step read from the encodings of the true states
            one = torch.stack([step(hT[:, k], aT[:, k]) for k in range(NSEG)], 1); im1 = wrap(pose(one)[1].numpy() - ah[:, :-1])   # one step from each true state, real action
            sg = np.sign(real) + (real == 0); R1, S1, I1 = np.abs(real).ravel() * DEG, (seen * sg).ravel() * DEG, (im1 * sg).ravel() * DEG; q["one_step"] = []
            for a_, b_ in [(0, 2), (2, 10), (10, 30), (30, 361)]:
                mk = (R1 >= a_) & (R1 < b_)
                if mk.sum() >= 5: q["one_step"].append({"bin": f"{a_}-{b_}", "n": int(mk.sum()), "real": float(np.median(R1[mk])), "readout_true": float(np.median(S1[mk])), "imagined": float(np.median(I1[mk]))})
            big = R1 >= 5; q["one_step_slope_imagined"] = float((I1[big] * R1[big]).sum() / (R1[big] ** 2).sum()) if big.any() else None; q["one_step_slope_readout"] = float((S1[big] * R1[big]).sum() / (R1[big] ** 2).sum()) if big.any() else None
            wr = rollout(aT); cum = lambda w: wrap(np.diff(np.concatenate([ah[:, :1], pose(w)[1].numpy()], 1), axis=1)).sum(1)
            RT = real.sum(1); sT = np.sign(RT) + (RT == 0); realT, seenT, imT = np.abs(RT) * DEG, seen.sum(1) * sT * DEG, cum(wr) * sT * DEG
        ws, cs = search()
        with torch.no_grad(): plT = cum(ws) * sT * DEG; q["search_cost_left"] = float(cs.median()); q["search_end_angle_err_deg"] = float(np.median(np.abs(wrap(pose(ws[:, -1])[1].numpy() - ang[:, -1]))) * DEG)
        q["eight_step"] = []; cuts = np.quantile(realT, [0, 1 / 3, 2 / 3, 1])
        for i in range(3):
            mk = (realT >= cuts[i]) & (realT <= cuts[i + 1]) if i == 2 else (realT >= cuts[i]) & (realT < cuts[i + 1])
            q["eight_step"].append({"n": int(mk.sum()), "real": float(np.median(realT[mk])), "readout_true": float(np.median(seenT[mk])), "real_actions": float(np.median(imT[mk])), "planner": float(np.median(plT[mk]))})
        den = (realT ** 2).sum(); q["eight_slope"] = {"readout_true": float((seenT * realT).sum() / den), "real_actions": float((imT * realT).sum() / den), "planner": float((plT * realT).sum() / den)}
        r[name] = q
        print(f"{arm} [{name}, n {n}] read-out error on true states: angle {q['probe_angle_err_deg']:.1f} deg, block position {q['probe_block_xy_err']:.1f}", flush=True)
        for b in q["one_step"]: print(f"   one step, real turn {b['bin']:>6s} deg (n {b['n']:4d}): real {b['real']:5.1f} | read-out of true states {b['readout_true']:+6.1f} | imagined with the real action {b['imagined']:+6.1f}", flush=True)
        print(f"   one step, slope on the real turn (turns of 5 deg or more): read-out {q['one_step_slope_readout']:.2f}, imagined {q['one_step_slope_imagined']:.2f}", flush=True)
        for i, b in enumerate(q["eight_step"]): print(f"   8 steps, {['small', 'medium', 'large'][i]:6s} real turn (n {b['n']:3d}): real {b['real']:5.1f} | read-out of true states {b['readout_true']:+6.1f} | real actions rolled out {b['real_actions']:+6.1f} | planner's plan {b['planner']:+6.1f}", flush=True)
        print(f"   8 steps, slope on the real turn: read-out {q['eight_slope']['readout_true']:.2f}, real actions {q['eight_slope']['real_actions']:.2f}, planner {q['eight_slope']['planner']:.2f} | planner's distance left {q['search_cost_left']:.2f}, end angle error {q['search_end_angle_err_deg']:.0f} deg", flush=True)
    rep[arm] = r; json.dump(rep, open(out, "w"))
