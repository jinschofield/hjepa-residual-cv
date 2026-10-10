"""Refit ONLY the duration head of a segmented run (level 2 of a 2-level model, or the top level of a 3-level one) on the
planning-time input (boundary state, macro-action embedding), with the rest of the model frozen.  Needs a feature cache of the
level below (l3_cache.py --level 1 for a segmented level 2; the standard level-2 cache for a segmented level 3).

    python refit_dur_head.py --run seg_rule13 --cache $HJEPA_HOME/l3cache/l1_train.pt --out seg_rule13_hfix"""
import argparse, json, os, shutil, sys, time, numpy as np, torch
from torch.nn import functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cache", required=True)
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3); a = ap.parse_args()
H = os.environ["HJEPA_HOME"]; dev = "cuda"; src = f"{H}/ckpts/ant/{a.run}/seed42"; dst = f"{H}/ckpts/ant/{a.out}/seed42"; os.makedirs(dst, exist_ok=True)
model = torch.load(f"{src}/{a.run}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); jepa = model.get_level(model.num_levels); d_max, d_min = int(jepa.seg_d_max), int(jepa.seg_d_min)
cache = Cache(a.cache, dev)
tabs = sorted(f for f in os.listdir(f"{src}/segments") if f.startswith("train_ep") and f.endswith(".npz")); table = BoundaryTable.load(f"{src}/segments/{tabs[-1]}")
# the table's n_steps must match the cache's resolution (level-1 steps for a level-2 run, level-2 steps for a level-3 run)
span = 1 + 3 * d_max; starts, lens = table_items(table, cache, span); print(f"{a.run}: table {tabs[-1]} -> {len(starts)} items; lengths {dict(zip(*np.unique(lens.cpu().numpy(), return_counts=True)))}", flush=True)
perm = torch.randperm(len(starts), device=dev); hold = perm[:20000]; tr = perm[20000:]
head = jepa.dur_head; head.train(); opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-3); t0 = time.time()
def forward(sel):
    emb, act = cache.span(starts[sel], span)
    with torch.no_grad(): h, c, latent = segment_states_and_actions(jepa, emb, act, lens[sel], d_max); x = torch.cat([h[:, :-1], jepa.action_embed(latent)], -1).reshape(-1, 2 * h.shape[-1])
    return head(x), (lens[sel] - d_min).reshape(-1)
for it in range(a.steps):
    sel = tr[torch.randint(len(tr), (a.batch,), device=dev)]; logits, y = forward(sel); loss = F.cross_entropy(logits, y); opt.zero_grad(); loss.backward(); opt.step()
    if (it + 1) % 500 == 0: print(f"step {it + 1}: ce {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
head.eval(); acc = {}
with torch.no_grad():
    logits, y = forward(hold); pred = logits.argmax(-1)
    for L in range(d_min, d_max + 1):
        m = y == L - d_min; acc[L] = (float((pred[m] == y[m]).float().mean()) if m.any() else None, int(m.sum()))
print("held-out accuracy by true length (planning-time input):", acc, flush=True)
model.eval(); torch.save(model, f"{dst}/{a.out}_object.ckpt"); shutil.copy(f"{src}/normalizer.pt", dst); shutil.copy(f"{src}/config.yaml", dst)
open(f"{dst}/DONE", "w").write(f"duration head refit from {a.run}: {json.dumps(acc)}\n"); print("saved", f"{dst}/{a.out}_object.ckpt")
