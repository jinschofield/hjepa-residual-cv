"""Refinement-sensitivity scores for state-dependent temporal allocation (2026-11-09, the reframed UG-STR experiment).
At every boundary b of the frozen level-1 stream, with the frozen UNIFORM-trained level 2 (lengths 1..3):
  coarse   : one length-2 prediction of the state at b+2 from h_b and the pooled 2-step macro-action
  refined  : two composed length-1 predictions of the same state
Scores (per step, saved for every episode):
  disagree = ||coarse - refined||^2 / scale      (does refinement change the predicted consequence?)
  e_coarse, e_refined = squared error of each against the true h_{b+2} / scale
  sens_rank = 1 - Spearman(cost_coarse, cost_refined) over K candidate 2-step action chunks (the true one + K-1 others from the batch),
              cost = distance of the predicted end state to the hindsight goal h_{b+2}   (does refinement change the ranking of plans?)
  sens_top1 = 1[argmin cost_coarse != argmin cost_refined]
  e1 = level 1's own one-step error at b (the density rule's signal), for correlation
scale = mean ||h_{b+2} - h_b||^2 over the shard.  Sharded over episodes; merge with refine_merge.py."""
import argparse, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_l3 import Cache, cached_error_pass
from models.jepa import segment_states_and_actions

def spearman_rows(A, B):
    ra = A.argsort(1).argsort(1).float(); rb = B.argsort(1).argsort(1).float()
    ra = ra - ra.mean(1, keepdim=True); rb = rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1) + 1e-8)

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--K", type=int, default=8); ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--d_max", type=int, default=3); ap.add_argument("--level", type=int, default=2); ap.add_argument("--max_eps", type=int, default=0)
    a = ap.parse_args(); dev = "cuda"; os.makedirs(a.out, exist_ok=True)
    m = torch.load(a.ckpt, map_location="cpu", weights_only=False).to(dev).eval(); jepa = m.get_level(a.level); lower = m.get_level(a.level - 1)
    cache = Cache(a.cache, dev); eps = cache.eps[a.shard::a.nshards]; eps = eps[: a.max_eps] if a.max_eps else eps
    e1 = cached_error_pass(lower, cache) if hasattr(lower, "predict") else None          # level 1 one-step error along every episode
    out = {}; t0 = time.time(); scale_acc = []
    # all boundaries of this shard's episodes with b + 2 < T, as flat start indices
    starts = []; owners = []
    for ep in eps:
        T = cache.T2[ep]; b = np.arange(0, T - 2); starts.append(cache.off[ep] + b); owners.append(np.stack([np.full(len(b), ep), b], 1))
    starts = np.concatenate(starts); owners = np.concatenate(owners); N = len(starts)
    res = {k: np.full(N, np.nan, dtype=np.float32) for k in ("disagree", "e_coarse", "e_refined", "sens_rank", "sens_top1", "scale")}
    for i in range(0, N, a.batch):
        idx = torch.as_tensor(starts[i : i + a.batch], device=dev); B = len(idx)
        emb, act = cache.span(idx, 3)                                                  # (B, 3, D1), (B, 3, Da)
        two = torch.full((B, 1), 2, device=dev, dtype=torch.long); ones = torch.ones((B, 2), device=dev, dtype=torch.long)
        h_c, c_c, _ = segment_states_and_actions(jepa, emb, act, two, a.d_max)         # h_c: (B, 2, D) boundary states b, b+2 ; c_c: (B, 1, D)
        h_r, c_r, _ = segment_states_and_actions(jepa, emb, act, ones, a.d_max)        # h_r: (B, 3, D) ; c_r: (B, 2, D)
        h0 = h_r[:, :1]; goal = h_r[:, 2]
        pred_c = jepa.predict(h0, c_c)[:, 0]
        s1 = jepa.predict(h0, c_r[:, :1]); pred_r = jepa.predict(s1, c_r[:, 1:2])[:, 0]
        sc = ((goal - h0[:, 0]) ** 2).flatten(1).sum(1); scale = sc.mean().clamp_min(1e-8); scale_acc.append(float(scale))
        dis = ((pred_c - pred_r) ** 2).flatten(1).sum(1) / scale; ec = ((pred_c - goal) ** 2).flatten(1).sum(1) / scale; er = ((pred_r - goal) ** 2).flatten(1).sum(1) / scale
        # decision sensitivity over K candidate 2-step action chunks: the true one + K-1 chunks borrowed from other rows of the batch
        cost_c = [((pred_c - goal) ** 2).flatten(1).sum(1)]; cost_r = [((pred_r - goal) ** 2).flatten(1).sum(1)]
        g = torch.Generator(device="cpu").manual_seed(i)
        for k in range(1, a.K):
            perm = torch.randperm(B, generator=g).to(dev); act_k = act[perm]
            _, cc, _ = segment_states_and_actions(jepa, emb, act_k, two, a.d_max); _, cr, _ = segment_states_and_actions(jepa, emb, act_k, ones, a.d_max)
            pc = jepa.predict(h0, cc)[:, 0]; pr = jepa.predict(jepa.predict(h0, cr[:, :1]), cr[:, 1:2])[:, 0]
            cost_c.append(((pc - goal) ** 2).flatten(1).sum(1)); cost_r.append(((pr - goal) ** 2).flatten(1).sum(1))
        Cc = torch.stack(cost_c, 1); Cr = torch.stack(cost_r, 1)
        rank_sens = 1 - spearman_rows(Cc, Cr); top1 = (Cc.argmin(1) != Cr.argmin(1)).float()
        sl = slice(i, i + B)
        for k, v in (("disagree", dis), ("e_coarse", ec), ("e_refined", er), ("sens_rank", rank_sens), ("sens_top1", top1)): res[k][sl] = v.float().cpu().numpy()
        res["scale"][sl] = float(scale)
        if (i // a.batch) % 50 == 0: print(f"shard {a.shard}: {i}/{N} boundaries, {time.time()-t0:.0f}s, disagree {np.nanmean(res['disagree'][:i+B]):.4f} e_c {np.nanmean(res['e_coarse'][:i+B]):.4f} e_r {np.nanmean(res['e_refined'][:i+B]):.4f} sens_rank {np.nanmean(res['sens_rank'][:i+B]):.3f}", flush=True)
    per_ep = {}
    for ep in eps:
        T = cache.T2[ep]; sel = owners[:, 0] == ep; rows = {k: np.full(T, np.nan, dtype=np.float32) for k in res}
        for k in res: rows[k][owners[sel, 1]] = res[k][sel]
        if e1 is not None: rows["e1"] = np.asarray(e1[ep], dtype=np.float32)
        per_ep[ep] = rows
    torch.save(per_ep, f"{a.out}/refine_shard{a.shard}of{a.nshards}.pt"); print("saved", len(per_ep), "episodes", "mean scale", np.mean(scale_acc), flush=True)
    sys.stdout.flush(); os._exit(0)

if __name__ == "__main__": main()
