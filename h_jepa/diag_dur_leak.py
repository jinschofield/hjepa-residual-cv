"""Does the jointly trained duration head read the segment length from the macro-action latent (a count channel: the macro-action
encoder sees exactly L unmasked action tokens), rather than from the dynamics?  On unseen episodes, with the arm's own rule:
  A. head accuracy with the segment's own latent (the held-out number already reported);
  B. head accuracy when each segment's latent is swapped for the latent of a random segment of a DIFFERENT length, state kept:
     if the prediction follows the swapped latent's length, the head reads length from the latent;
  C. a linear probe from the 4-d latent alone to the length;
  D. head accuracy on planner-style latents: the arm's latent-action queue entries (what the planner starts from), paired with the
     same states - the distribution of lengths it would choose in the planner's input regime.
Usage: diag_dur_leak.py <arm> --mode rule ... --cache <val cache>"""
import argparse, json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, build_table
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = "cuda"
ap = argparse.ArgumentParser(); ap.add_argument("arm"); ap.add_argument("--mode", required=True); ap.add_argument("--stride", type=int, default=2)
ap.add_argument("--d_min", type=int, default=1); ap.add_argument("--d_max", type=int, default=3); ap.add_argument("--target_mean", type=float, default=None)
ap.add_argument("--quantile", type=float, default=0.75); ap.add_argument("--ema_decay", type=float, default=0.8); ap.add_argument("--hist", default="1:0.34;2:0.33;3:0.33")
ap.add_argument("--cache", default=f"{H}/l3cache/val.pt"); a = ap.parse_args()
cache = Cache(a.cache, dev)
m = torch.load(f"{H}/ckpts/ant/{a.arm}/seed42/{a.arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j3 = m.get_level(3); d_max = int(j3.seg_d_max); d_min = int(j3.seg_d_min)
with torch.no_grad(): table = build_table(a, m, cache)
span = 1 + 3 * d_max; starts, lens = table_items(table, cache, span)
sel = torch.randperm(len(starts), device=dev)[:40000]; starts, lens = starts[sel], lens[sel]
def head(h, lat): return j3.dur_head(torch.cat([h[:, :-1], j3.action_embed(lat)], -1).reshape(-1, 2 * h.shape[-1])).argmax(-1).view(lat.shape[0], lat.shape[1]) + d_min
with torch.no_grad():
    emb, act = cache.span(starts, span); h, c, latent = segment_states_and_actions(j3, emb, act, lens, d_max)
    pA = head(h, latent); L = lens; rep = {"n": int(L.numel()), "A_own_latent_acc": float((pA == L).float().mean())}
    # B: swap latents across segments of a different length
    flatL = L.reshape(-1); flat_lat = latent.reshape(-1, latent.shape[-1]); perm = torch.randperm(flatL.numel(), device=dev)
    diff = flatL[perm] != flatL; tries = 0
    while (~diff).any() and tries < 20:          # re-draw partners until every segment has a partner of a different length
        idx = (~diff).nonzero().squeeze(1); perm[idx] = torch.randint(0, flatL.numel(), (idx.numel(),), device=dev); diff = flatL[perm] != flatL; tries += 1
    swapped = flat_lat[perm].view_as(latent); pB = head(h, swapped); Lsw = flatL[perm].view_as(L)
    rep["B_swapped_latent"] = {"acc_vs_true_length": float((pB == L).float().mean()), "acc_vs_swapped_latent_length": float((pB == Lsw).float().mean()), "pairs_with_different_length": float(diff.float().mean())}
    # C: linear probe latent -> length (multinomial logistic regression, 300 full-batch steps), train/test split
    X = flat_lat.float(); y = (flatL - d_min).long(); n = X.shape[0]; tr = torch.zeros(n, dtype=torch.bool, device=dev); tr[: int(0.7 * n)] = True
    W = torch.zeros(X.shape[1], d_max - d_min + 1, device=dev, requires_grad=True); b = torch.zeros(d_max - d_min + 1, device=dev, requires_grad=True); opt = torch.optim.LBFGS([W, b], max_iter=300)
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(X[tr] @ W + b, y[tr]); loss.backward(); return loss
    with torch.enable_grad(): opt.step(closure)
    pC = (X[~tr] @ W + b).argmax(-1); rep["C_linear_probe_latent_only_acc"] = float((pC == y[~tr]).float().mean()); rep["C_majority_class_acc"] = float(torch.bincount(y).max() / n)
    # D: planner-style latents: entries of the arm's latent-action queue, paired with the same states
    q = j3.get_latent_action_queue()
    if q is not None and len(q):
        qi = torch.randint(0, q.shape[0], (flatL.numel(),), device=dev); qlat = q[qi].to(latent.dtype).view_as(latent); pD = head(h, qlat)
        rep["D_queue_latents"] = {"pred_hist": {int(k): int((pD == k).sum()) for k in range(d_min, d_max + 1)}, "acc_vs_true_length": float((pD == L).float().mean())}
    rep["true_hist"] = {int(k): int((L == k).sum()) for k in range(d_min, d_max + 1)}
print(a.arm, "LEAKPROBE", json.dumps(rep), flush=True)
