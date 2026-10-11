"""What does the duration head predict under PLANNING-time inputs (boundary state + macro-action embedding, no duration embedding)?
Histogram of predicted vs true length on each arm's own training segments."""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = "cuda"; cache = Cache(os.environ.get("HJEPA_L3CACHE") or f"{H}/l3cache/train.pt", dev)   # HJEPA_L3CACHE: e.g. l3cache/ours_train.pt for the row-2 (own base) arms
for arm in sys.argv[1:]:
    m = torch.load(f"{H}/ckpts/ant/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j3 = m.get_level(3); d_max = int(j3.seg_d_max)
    tabs = sorted(f for f in os.listdir(f"{H}/ckpts/ant/{arm}/seed42/segments") if f.startswith("train_ep") and f.endswith(".npz"))
    table = BoundaryTable.load(f"{H}/ckpts/ant/{arm}/seed42/segments/{tabs[-1]}") if tabs else BoundaryTable.fixed({e: cache.T2[e] for e in cache.eps}, 2)
    span = 1 + 3 * d_max; starts, lens = table_items(table, cache, span); sel = torch.randperm(len(starts), device=dev)[:40000]; starts, lens = starts[sel], lens[sel]
    with torch.no_grad():
        emb, act = cache.span(starts, span); h, c, latent = segment_states_and_actions(j3, emb, act, lens, d_max)
        ae = j3.action_embed(latent)
        p_train = j3.dur_head(torch.cat([h[:, :-1], c], -1).reshape(-1, 2 * h.shape[-1])).argmax(-1).view(-1, 3) + j3.seg_d_min
        p_test = j3.dur_head(torch.cat([h[:, :-1], ae], -1).reshape(-1, 2 * h.shape[-1])).argmax(-1).view(-1, 3) + j3.seg_d_min
    rep = {}
    for L in sorted(set(lens.flatten().tolist())):
        mk = lens == L; rep[f"true_len{L}"] = dict(n=int(mk.sum()), acc_train_input=float((p_train[mk] == L).float().mean()), acc_planning_input=float((p_test[mk] == L).float().mean()),
                                                 planning_pred_hist={int(k): int((p_test[mk] == k).sum()) for k in range(j3.seg_d_min, d_max + 1)})
    print(arm, json.dumps(rep), flush=True)
