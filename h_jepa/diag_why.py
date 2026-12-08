"""Dec 6: WHY does the residual top level behave differently from plain?  CPU only, nothing trained, validation windows only.
Both models are the same network with the same loss; the only difference is  next = P(z, a)  (plain)  against  next = z + P(z, a)  (residual).
Part A, an off-data latent action (a_s = mean + s * (a - mean), s = 1, 2, 3, 4), one step:
  move_s      |step(z, a_s) - z| / median true step
  gain_far_s  the SAME action applied to two different real states: |out_i - out_j| / |z_i - z_j|  (1 = the difference between the states is carried
              over intact; away from 1 = the action distorts the copy of the state);  cos_far_s = cosine between the two differences
  gain_near_s the same for two consecutive real states (one step apart)
  jump_s      |step(z, a_s) - step(z, a_1)| / median true step, and jump_state_s = |J_i - J_j| / |J_i| for the same action on two states
              (0 = the off-data jump is the same whatever the state; near 1.4 = it is a different jump for every state)
Part B, a state pushed off the real states along the straight line to a far real state g (z_t = z + t (g - z), t = 0.1, 0.25, 0.5), true actions:
  keep1_t     share of that push still present after ONE step: <step(z_t, a) - step(z, a), d> / <d, d>, d = t (g - z)
  keepK_t     the same after K = 8 steps of the true plan;  keep1r_t, keepKr_t: the same for a push of equal size in a random direction
usage: diag_why.py ENV TAG ARM [ARM ...]      WHY_QUICK=1: 60 windows"""
import json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]; torch.manual_seed(0); QUICK = bool(int(os.environ.get("WHY_QUICK", 0))); K = 8; N = 60 if QUICK else 600
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt'}.get(env, env + '_l1_val.pt') }", "cpu"); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
out = f"{H}/results/diag/why_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(torch.as_tensor(v).float().nanmedian()); nrm = lambda x: x.norm(dim=-1)
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
        def rollout(h_, a_):
            hs, cur = [], h_
            for k in range(a_.shape[1]):
                e_ = j.predict(cur[:, None], j.action_embed(a_[:, k][:, None]).float() + de2)[:, 0]
                cur = e_ if not fact else j.factored_combine(cur[:, None], a_[:, k][:, None], torch.full((cur.shape[0], 1), 2.0), e_[:, None])[:, 0]
                hs.append(cur)
            return torch.stack(hs, 1)
        step = lambda h_, a_: rollout(h_, a_[:, None])[:, 0]
        starts, lens = table_items(vt, vc, 1 + K * 2, n_segments=K); idx = torch.randperm(starts.numel(), generator=torch.Generator().manual_seed(0))[:N]
        emb, act = vc.span(starts[idx], 1 + K * 2)
        with torch.no_grad():
            hW, _, aW = segment_states_and_actions(j, emb, act, lens[idx], d_max); hW, aW = hW.float(), aW.float(); A = aW.shape[-1]; n = hW.shape[0]
            st = float(nrm(hW[:, 1:] - hW[:, :-1]).median()); q = getattr(j, "latent_action_queue", None)
            q = q.detach().float().reshape(-1, A) if (torch.is_tensor(q) and q.numel() > 0) else aW.reshape(-1, A); qm = q.mean(0)
            perm = torch.roll(torch.arange(n), n // 2); z, z2, zn, a = hW[:, 0], hW[perm, 0], hW[:, 1], aW[:, 0]
            r = {"env": env, "factored": fact, "mode": getattr(j, "factored_mode", None), "n": n, "step_true": st, "state_norm": md(nrm(z)), "state_norm_centered": md(nrm(z - hW[:, 0].mean(0))), "pair_far": md(nrm(z - z2)) / st}
            o1 = step(z, a); A_ = {}
            for s in (1.0, 2.0, 3.0, 4.0):
                a_s = qm + s * (a - qm); oi, oj, on = step(z, a_s), step(z2, a_s), step(zn, a_s); Ji, Jj = oi - o1, oj - step(z2, a)
                A_[str(int(s))] = {"move": md(nrm(oi - z)) / st, "gain_far": md(nrm(oi - oj) / nrm(z - z2)), "cos_far": md(torch.cosine_similarity(oi - oj, z - z2, dim=-1)),
                                   "gain_near": md(nrm(oi - on) / nrm(z - zn).clamp_min(1e-9)), "cos_near": md(torch.cosine_similarity(oi - on, z - zn, dim=-1)),
                                   "jump": md(nrm(Ji)) / st, "jump_state": (md(nrm(Ji - Jj) / nrm(Ji).clamp_min(1e-9)) if s > 1 else 0.0),
                                   "copy_err_far": md(nrm((oi - oj) - (z - z2))) / st}
            r["A"] = A_; g = hW[perm, -1]; baseK = rollout(z, aW); B_ = {}; gen = torch.Generator().manual_seed(1)
            for t in (0.1, 0.25, 0.5):
                d = t * (g - z); rd = torch.randn(d.shape, generator=gen); rd = rd / nrm(rd)[:, None] * nrm(d)[:, None]; e = {"push": md(nrm(d)) / st}
                for nm, dd in (("", d), ("r", rd)):
                    oK = rollout(z + dd, aW); keep = lambda o_, b_: md(((o_ - b_) * dd).sum(-1) / (dd * dd).sum(-1))
                    e["keep1" + nm] = keep(oK[:, 0], baseK[:, 0]); e["keepK" + nm] = keep(oK[:, -1], baseK[:, -1]); e["size1" + nm] = md(nrm(oK[:, 0] - baseK[:, 0]) / nrm(dd)); e["sizeK" + nm] = md(nrm(oK[:, -1] - baseK[:, -1]) / nrm(dd))
                B_[str(t)] = e
            r["B"] = B_
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); f2 = lambda d_: {k: round(v, 2) for k, v in d_.items()}
        print(arm, "| true step %.2f, state norm %.1f (centred %.1f), far pair %.1f steps" % (st, r["state_norm"], r["state_norm_centered"], r["pair_far"]), flush=True)
        for s, v in A_.items(): print("   A s=%s" % s, f2(v), flush=True)
        for t, v in B_.items(): print("   B t=%s" % t, f2(v), flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-1500:], flush=True)
        if QUICK: raise
print("done", flush=True)
