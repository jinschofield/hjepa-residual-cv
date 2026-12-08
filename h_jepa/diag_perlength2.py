"""Per-length prediction error vs training histogram, for any environment and level, with a per-model normalisation.
usage: diag_perlength2.py ENV LEVEL ARM [ARM ...]   (ENV ant|pusht; LEVEL 2 reads the level-1 cache, LEVEL 3 the level-2 cache)
For each arm, on a common random-length validation table (uniform over 1..3, fixed seed): held-out teacher-forced one-step error by true
segment length, in the arm's own upper embedding; the no-change baseline ||h_{k+1} - h_k||^2 by length in the same embedding; and their
ratio (relative error), which is comparable across models with different embedding scales.  Merges into results/diag/perlength2.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = os.environ.get("PL_DEV", "cuda"); env, level = sys.argv[1], int(sys.argv[2]); arms = sys.argv[3:]
cache = os.environ.get("PL_CACHE") or {("ant", 2): "l1_val.pt", ("ant", 3): "val.pt", ("pusht", 2): "pusht_l1_val.pt", ("pusht", 3): "pusht_val.pt"}[(env, level)]   # PL_CACHE: a joint model's own level-1 cache
vc = Cache(f"{H}/l3cache/{cache}", dev); vt = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, 123)
out = f"{H}/results/diag/perlength2.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(level); d_max = int(j.seg_d_max)
    starts, lens = table_items(vt, vc, 1 + 3 * 3); keep = (lens <= d_max).all(1); starts, lens = starts[keep], lens[keep]
    errs, bases = [], []
    with torch.no_grad():
        for i in range(0, starts.numel(), 2048):
            emb, act = vc.span(starts[i:i + 2048], 1 + 3 * 3); h, c, _ = segment_states_and_actions(j, emb, act, lens[i:i + 2048], d_max)
            errs.append(((j.predict(h[:, :3], c[:, :3]) - h[:, 1:4]) ** 2).mean(-1).float().cpu()); bases.append(((h[:, 1:4] - h[:, :3]) ** 2).mean(-1).float().cpu())
    err, base, L = torch.cat(errs), torch.cat(bases), lens.cpu()
    st = f"{H}/ckpts/{env}/{arm}/seed42/segments"; tabs = sorted(f for f in os.listdir(st) if f.startswith("stats_ep")) or ["stats_init.json"]
    hs = json.load(open(f"{st}/{tabs[-1]}"))["hist"]; tot = sum(hs.values()); tr = {int(k): round(v / tot, 3) for k, v in hs.items()}
    r = {"env": env, "level": level, "train_hist": tr, "n": int(L.numel()), "embed_var": float(h.float().var(0).mean()),
         "val_err_by_len": {int(k): float(err[L == k].mean()) for k in range(1, d_max + 1) if (L == k).any()},
         "copy_err_by_len": {int(k): float(base[L == k].mean()) for k in range(1, d_max + 1) if (L == k).any()}}
    r["rel_err_by_len"] = {k: r["val_err_by_len"][k] / r["copy_err_by_len"][k] for k in r["val_err_by_len"]}
    r["cache"] = cache; rep[f"{env}/{arm}"] = r; print(f"{env}/{arm}", json.dumps(r), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print("saved")
