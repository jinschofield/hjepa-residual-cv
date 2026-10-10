"""Offline diagnostics for the level-3 arms on the cache: the duration head's predicted-length histogram on each arm's own training
segments, and the one-step prediction error by true segment length (fixed-2 grid and the arm's own table).  Prints JSON per arm."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = "cuda"; cache = Cache(f"{H}/l3cache/val.pt", dev)


@torch.no_grad()
def stats(jepa3, table, d_max, n=40000):
    span = 1 + 3 * d_max; starts, lens = table_items(table, cache, span)
    sel = torch.randperm(len(starts), device=dev)[:n]; starts, lens = starts[sel], lens[sel]; out = {}
    emb, act = cache.span(starts, span); h, c, _ = segment_states_and_actions(jepa3, emb, act, lens, d_max)
    pred = jepa3.predict(h[:, :3], c[:, :3]); err = ((pred - h[:, 1:4]) ** 2).mean(-1)                  # (B, 3) per segment
    logits = jepa3.dur_head(torch.cat([h[:, :-1], c], -1).reshape(-1, 2 * h.shape[-1])); dpred = (logits.argmax(-1) + jepa3.seg_d_min).view(-1, 3)
    for L in sorted(set(lens.flatten().tolist())):
        m = lens == L; out[f"len{L}"] = dict(n=int(m.sum()), one_step_err=float(err[m].mean()), pred_len_hist={int(k): int((dpred[m] == k).sum()) for k in range(jepa3.seg_d_min, jepa3.seg_d_max + 1)})
    out["overall_pred_len_hist"] = {int(k): int((dpred == k).sum()) for k in range(jepa3.seg_d_min, jepa3.seg_d_max + 1)}
    return out


for arm in sys.argv[1:]:
    m = torch.load(f"{H}/ckpts/ant/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j3 = m.get_level(3); d_max = int(j3.seg_d_max)
    rep = {"fixed2_grid": stats(j3, BoundaryTable.fixed({e: cache.T2[e] for e in cache.eps}, 2), d_max)}
    tabs = sorted([f for f in os.listdir(f"{H}/ckpts/ant/{arm}/seed42/segments") if f.startswith("train_ep") and f.endswith(".npz")])
    if tabs:                                                   # the arm's own (training-split) table, applied to val episodes is not possible: report on train cache instead
        tr = Cache(f"{H}/l3cache/train.pt", dev); globals()["cache"] = tr
        rep["own_table_train"] = stats(j3, BoundaryTable.load(f"{H}/ckpts/ant/{arm}/seed42/segments/{tabs[-1]}"), d_max); globals()["cache"] = Cache(f"{H}/l3cache/val.pt", dev)
    print(arm, json.dumps(rep), flush=True)
