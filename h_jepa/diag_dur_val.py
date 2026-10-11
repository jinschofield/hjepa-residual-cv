"""Held-out check of the duration head: rebuild the arm's rule on the VALIDATION cache (same train_l3 build_table code), then score
the head under planning-time inputs (boundary state + macro-action embedding) on those unseen segments.
Usage: diag_dur_val.py <arm> --mode rule|split ... (the arm's train_l3 segmentation arguments) [--cache <val cache>]"""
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
m = torch.load(f"{H}/ckpts/ant/{a.arm}/seed42/{a.arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j3 = m.get_level(3); d_max = int(j3.seg_d_max)
with torch.no_grad(): table = build_table(a, m, cache)                                  # the arm's own rule, applied to unseen episodes
span = 1 + 3 * d_max; starts, lens = table_items(table, cache, span)
sel = torch.randperm(len(starts), device=dev)[:40000]; starts, lens = starts[sel], lens[sel]
with torch.no_grad():
    emb, act = cache.span(starts, span); h, c, latent = segment_states_and_actions(j3, emb, act, lens, d_max)
    p_test = j3.dur_head(torch.cat([h[:, :-1], j3.action_embed(latent)], -1).reshape(-1, 2 * h.shape[-1])).argmax(-1).view(-1, 3) + j3.seg_d_min
rep = {"n_segments": int(lens.numel()), "val_hist": {int(L): int((lens == L).sum()) for L in range(j3.seg_d_min, d_max + 1)}, "acc_planning_input": float((p_test == lens).float().mean())}
for L in sorted(set(lens.flatten().tolist())):
    mk = lens == L; rep[f"true_len{L}"] = dict(n=int(mk.sum()), acc_planning_input=float((p_test[mk] == L).float().mean()), planning_pred_hist={int(k): int((p_test[mk] == k).sum()) for k in range(j3.seg_d_min, d_max + 1)})
print(a.arm, "VALIDATION", json.dumps(rep), flush=True)
