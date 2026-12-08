"""How much does uncertainty move the density rule's cuts? (Nov 6)  usage: diag_cond_hist.py ENV ARM [ARM ...]
For each arm's final training table: recompute the frozen lower level's one-step errors on the training cache, the density rule's local
uncertainty z_b at every segment start (same formula: log mean error over the next d_max steps, standardised, clipped), split segment starts
into uncertain / middle / calm thirds, and report the length histogram within each third.  A random control is flat across thirds; the density
rule should be short-heavy in the uncertain third and long-heavy in the calm third.  Merges into results/diag/cond_hist.json."""
import json, os, sys, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, cached_error_pass
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; dev = "cuda" if torch.cuda.is_available() else "cpu"; env = sys.argv[1]; arms = sys.argv[2:]
CACHE = {"ant": "l1_train.pt", "pusht": "pusht_l1_train.pt", "cube": "cube_l1_train.pt", "fourroom": "fourroom_l1_train.pt"}[env]
cache = Cache(f"{H}/l3cache/{CACHE}", dev); out = f"{H}/results/diag/cond_hist.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
base = torch.load(f"{H}/ckpts/{env}/{arms[0]}/seed42/{arms[0]}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval()
err = cached_error_pass(base.get_level(1), cache)                                   # frozen level 1: identical for every arm on this env
d_max = 3; loc = {}
for ep, e in err.items():
    e = np.asarray(e, dtype=float); e = np.where(np.isfinite(e), e, np.nan); T = len(e); w = np.full(T, np.nan)
    for t in range(0, T - 1): w[t] = np.log(np.nanmean(e[t + 1:t + 1 + d_max]) + 1e-8)
    loc[ep] = w
allw = np.concatenate([v[~np.isnan(v)] for v in loc.values()]); mu, sd = float(allw.mean()), float(allw.std() + 1e-8)
z = {ep: np.clip(np.nan_to_num((loc[ep] - mu) / sd, nan=0.0), -3, 3) for ep in loc}
for arm in arms:
    st = f"{H}/ckpts/{env}/{arm}/seed42/segments"; tabs = sorted(glob.glob(f"{st}/table_after_ep*.npz"), key=lambda f: int(f.split("ep")[-1].split(".")[0]))
    if not tabs: print("skip", arm); continue
    tab = BoundaryTable.load(tabs[-1]); zs, ls = [], []
    for ep, b in tab.bounds.items():
        b = np.asarray(b)
        if ep not in z or len(b) < 2: continue
        starts, lens = b[:-1], np.diff(b); zz = z[ep][np.minimum(starts, len(z[ep]) - 1)]; zs.append(zz); ls.append(lens)
    zs, ls = np.concatenate(zs), np.concatenate(ls); q1, q2 = np.quantile(zs, [1 / 3, 2 / 3])
    r = {"env": env, "table": os.path.basename(tabs[-1]), "n_segments": int(len(ls)), "overall": {}, "uncertain": {}, "middle": {}, "calm": {}, "z_terciles": [float(q1), float(q2)]}
    for name, m in (("overall", np.ones_like(zs, bool)), ("calm", zs <= q1), ("middle", (zs > q1) & (zs <= q2)), ("uncertain", zs > q2)):
        for d in (1, 2, 3): r[name][str(d)] = float(np.mean(ls[m] == d))
        r[name]["mean_len"] = float(ls[m].mean())
    rep[f"{env}/{arm}"] = r; print(f"{env}/{arm}", json.dumps(r), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print("saved")
