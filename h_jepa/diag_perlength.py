"""Per-length prediction ability vs training exposure.  For each arm: held-out one-step error by TRUE segment length on a common
random-length validation table (uniform over 1..3, fixed seed), next to the arm's training length histogram."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = "cuda"; vc = Cache(f"{H}/l3cache/val.pt", dev)
vt = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, 123); rep = {}
for arm in sys.argv[1:]:
    m = torch.load(f"{H}/ckpts/ant/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j3 = m.get_level(3); d_max = int(j3.seg_d_max)
    starts, lens = table_items(vt, vc, 1 + 3 * 3); keep = (lens <= d_max).all(1); starts, lens = starts[keep], lens[keep]
    with torch.no_grad():
        emb, act = vc.span(starts, 1 + 3 * 3); h, c, _ = segment_states_and_actions(j3, emb, act, lens, d_max)
        err = ((j3.predict(h[:, :3], c[:, :3]) - h[:, 1:4]) ** 2).mean(-1)
    tr = {}
    st = f"{H}/ckpts/ant/{arm}/seed42/segments"
    tabs = sorted(f for f in os.listdir(st) if f.startswith("stats_ep") or f == "stats_init.json")
    if tabs: hs = json.load(open(f"{st}/{tabs[-1]}"))["hist"]; tot = sum(hs.values()); tr = {int(k): round(v / tot, 3) for k, v in hs.items()}
    rep[arm] = {"train_hist": tr, "val_err_by_len": {int(L): float(err[lens == L].mean()) for L in range(1, d_max + 1) if (lens == L).any()}, "n": int(lens.numel())}
    print(arm, json.dumps(rep[arm]), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(f"{H}/results/diag/perlength.json", "w"), indent=1); print("saved")
