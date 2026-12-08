"""Dec 7: do the candidate plans of a length-loss model look MORE DIFFERENT from each other (are better plans more detectable)?  CPU, nothing trained.
The search is diag_lenmech.py part B, unchanged: 50 evaluation tasks, 32 candidates (queue mean + noise of one queue-std per dimension, clipped to the
2-98% box; candidate 0 is the mean), AdamW 0.1, clip after every step, early stop (30 iterations minimum, patience 5, 1% relative), length input held at 2,
score = squared distance of the plan's end to the goal / squared start-to-goal distance.  "left" = sqrt(score) = share of the way left.
Per task, over the 32 candidates, at the START (iteration 0) and at the STOP (the task's stop iteration):
 P1 left: best, median, worst, worst - best, standard deviation, (median - best) / median.
 P2 mean pairwise distance between the candidates' final imagined states, in real length-2 moves and as a share of the start-to-goal distance; the same
    for read-out positions when ckpts/<env>/<arm>/seed42/pos_probe.pt exists (fit_posprobe.py, fitted on training episodes).
 P3 rank correlation across candidates between a plan's mean imagined move and its left (negative = bigger-move candidates score better).
Every number is the median over tasks (mean also stored as *_mean).  Length-loss arms also run with the imagined moves capped at CAP real moves
(the penalty of diag_lenmech.py, weight 10); the cap acts through the search, so the START of the capped run equals the uncapped START by construction.
usage: diag_planspread.py ENV ARM [ARM ...]     LM_QUICK=1   ->  results/diag/planspread_<env>__<arm>.json (merge with planspread_table.py)"""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
H = os.environ["HJEPA_HOME"]; env, arms = sys.argv[1], sys.argv[2:]; torch.manual_seed(0); QUICK = bool(int(os.environ.get("LM_QUICK", 0)))
S = 8 if QUICK else 32; STEPS = 40 if QUICK else 90; LR = 0.1; MIN_ITS, PATIENCE, REL = 30, 5, 1e-2; KT = {"ant": 9, "fourroom": 12}[env]; K = 8; CAP = float(os.environ.get("LM_CAP", 1.0))
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt'}.get(env, env + '_l1_val.pt') }", "cpu"); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
md = lambda v: float(torch.as_tensor(v).float().nanmedian()); mn = lambda v: float(torch.as_tensor(v).float().nanmean()); nrm = lambda x: x.norm(dim=-1); rnd = lambda v: round(float(v), 4)
def stop_point(best):
    n = best.shape[1]; ref = torch.full((n,), float("inf")); stalled = torch.zeros(n, dtype=torch.long); stop = torch.full((n,), best.shape[0], dtype=torch.long); done = torch.zeros(n, dtype=torch.bool)
    for t in range(best.shape[0]):
        imp = ((ref - best[t]) > REL * ref.abs().clamp_min(1e-12)) | ~torch.isfinite(ref)
        ref = torch.where(imp & ~done, best[t], ref); stalled = torch.where(imp, torch.zeros_like(stalled), stalled + 1)
        s_ = (~done) & (t + 1 >= MIN_ITS) & (stalled >= PATIENCE); stop[s_] = t + 1; done |= s_
    return stop
def ranks(x): return x.argsort(1).argsort(1).float()
def spearman(x, y):
    rx, ry = ranks(x), ranks(y); rx = rx - rx.mean(1, keepdim=True); ry = ry - ry.mean(1, keepdim=True); return (rx * ry).sum(1) / (rx.norm(dim=1) * ry.norm(dim=1)).clamp_min(1e-9)
def pair(X):
    """(nb, S, d) -> (nb,) mean pairwise distance between the S candidates."""
    d = torch.cdist(X, X); s = X.shape[1]; return d.sum((1, 2)) / (s * (s - 1))
for arm in arms:
    out = f"{H}/results/diag/planspread_{env}__{arm}{'_quick' if QUICK else ''}.json"
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    if os.path.exists(out) and json.load(open(out)).get(arm, {}).get("complete") and not QUICK: print("skip (already complete)", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    for p in m.parameters(): p.requires_grad_(False)
    kind = "no length loss" if "_nd" in arm else ("plain" if "fixed2" in arm else "length loss")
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
    q = j.latent_action_queue.detach().float().reshape(-1, A); qm, qs, lo, hi = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0)
    pp = f"{H}/ckpts/{env}/{arm}/seed42/pos_probe.pt"; pos = None
    if os.path.exists(pp):
        P = torch.load(pp, map_location="cpu", weights_only=False); pos = lambda h_: torch.cat([(h_ - P["mu"]) / P["sd"], torch.ones(*h_.shape[:-1], 1)], -1) @ P["W"]
    ec = Cache(f"{H}/l3cache/evaltraj_{env}_l1.pt", "cpu"); tasks = sorted(ec.eps); tasks = tasks[:4] if QUICK else tasks; h0s, gs = [], []
    for e in tasks:
        T = ec.T2[e]; n = (T - 1) // 2; em, ac = ec.episode(e)
        with torch.no_grad(): h, _, _ = segment_states_and_actions(j, em[None, : 2 * n + 1], ac[None, : 2 * n + 1], torch.full((1, n), 2, dtype=torch.long), d_max)
        h0s.append(h[0, 0].float()); gs.append(h[0, -1].float())
    h0, g_ = torch.stack(h0s), torch.stack(gs); nb = h0.shape[0]; d0 = ((h0 - g_) ** 2).sum(-1).clamp_min(1e-9)
    hh, gg, dd = h0.repeat_interleave(S, 0), g_.repeat_interleave(S, 0), d0.repeat_interleave(S, 0); pd0 = nrm(pos(h0) - pos(g_)).clamp_min(1e-9) if pos is not None else None
    def search(cap):
        gen = torch.Generator().manual_seed(1000); noise = torch.randn(nb, S, KT, A, generator=gen) * qs; noise[:, 0] = 0
        a = (qm.view(1, 1, 1, -1) + noise).clamp(lo, hi).reshape(nb * S, KT, A).requires_grad_(True); opt = torch.optim.AdamW([a], lr=LR); best = torch.zeros(STEPS, nb); LF, SP, PW, PP = [], [], [], []
        steps_of = lambda W: nrm(torch.cat([hh[:, None], W], 1).diff(dim=1)) / st
        for step in range(STEPS):
            W = rollout(hh, a); cp = ((W[:, -1] - gg) ** 2).sum(-1) / dd; c = cp + (cap[1] * (torch.relu(steps_of(W) - cap[0]) ** 2).mean(1) if cap else 0)
            opt.zero_grad(); c.sum().backward(); bi = c.detach().view(nb, S).argmin(1); best[step] = cp.detach().view(nb, S)[torch.arange(nb), bi]
            with torch.no_grad():
                E = W.detach()[:, -1].view(nb, S, -1); LF.append(cp.detach().sqrt().view(nb, S)); SP.append(steps_of(W.detach()).mean(1).view(nb, S)); PW.append(pair(E))
                if pos is not None: PP.append(pair(pos(E)))
            opt.step()
            with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
        stop = stop_point(best); si = (stop - 1).clamp(0, STEPS - 1); ar = torch.arange(nb); LF, SP, PW = torch.stack(LF), torch.stack(SP), torch.stack(PW); PP = torch.stack(PP) if PP else None; o = {"stop_it": rnd(md(stop.float()))}
        for nm, lf, sp, pw, ppos in (("start", LF[0], SP[0], PW[0], PP[0] if PP is not None else None), ("stop", LF[si, ar], SP[si, ar], PW[si, ar], PP[si, ar] if PP is not None else None)):
            b, me, w, sd_ = lf.min(1).values, lf.median(1).values, lf.max(1).values, lf.std(1); so = (me - b) / me.clamp_min(1e-9); rho = spearman(sp, lf)
            d = {"best": b, "median": me, "worst": w, "worst_minus_best": w - b, "sd": sd_, "standout": so, "pair_moves": pw / st, "pair_share": pw / d0.sqrt(), "rho_move_left": rho, "move_best": sp[ar, lf.argmin(1)], "move_median": sp.median(1).values,
                 "move_sd": sp.std(1), "arrive_best": (b < 0.3).float(), "share_candidates_arrive": (lf < 0.3).float().mean(1)}
            if ppos is not None: d["pos_pair"] = ppos; d["pos_pair_share"] = ppos / pd0
            for k_, v_ in d.items(): o[f"{nm}_{k_}"] = rnd(md(v_)); o[f"{nm}_{k_}_mean"] = rnd(mn(v_))
        return o
    r = {"env": env, "kind": kind, "A": int(A), "step_true": st, "n_tasks": int(nb), "candidates": S, "pos_probe": pos is not None, "task_dist_moves": rnd(md(d0.sqrt()) / st), "free": search(None)}
    json.dump({arm: r}, open(out, "w"), indent=1); print(arm, kind, "free", json.dumps({k: v for k, v in r["free"].items() if not k.endswith("_mean")}), flush=True)
    if kind == "length loss" or os.environ.get("PS_CAP_ALL"):
        r["cap"] = search((CAP, 10.0)); json.dump({arm: r}, open(out, "w"), indent=1); print(arm, kind, "cap", json.dumps({k: v for k, v in r["cap"].items() if not k.endswith("_mean")}), flush=True)
    r["complete"] = True; json.dump({arm: r}, open(out, "w"), indent=1)
print("done", flush=True)
