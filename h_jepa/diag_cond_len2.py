"""Nov 4: each level-2 model's length-2 prediction error in uncertain vs calm states (the density rule trains length 2 only in
medium-uncertainty states; held-2 planning asks for it everywhere).  usage: diag_cond_len2.py ENV MODEL [MODEL ...]"""
import os, sys, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = "cuda" if torch.cuda.is_available() else "cpu"; env = sys.argv[1]; models = sys.argv[2:]
CACHE = {"ant": "l1_val.pt", "pusht": "pusht_l1_val.pt", "cube": "cube_l1_val.pt", "fourroom": "fourroom_l1_val.pt"}[env]
vc = Cache(f"{H}/l3cache/{CACHE}", dev); eps = vc.eps; n_steps = {e: vc.T2[e] for e in eps}
base = torch.load(f"{H}/ckpts/{env}/{models[0]}/seed42/{models[0]}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j1 = base.get_level(1)
loc = {}
with torch.no_grad():
    for e in eps:
        emb, act = vc.episode(e); T = emb.shape[0]; err = torch.full((T,), float("nan"), device=dev)
        for t in range(1, T):
            s = max(0, t - 3); err[t] = ((j1.predict(emb[None, s:t], act[None, s:t])[0, -1] - emb[t]) ** 2).mean()
        w = torch.full((T,), float("nan"), device=dev)
        for t in range(T - 1): w[t] = torch.log(err[t + 1 : t + 4].nanmean() + 1e-8)
        loc[e] = w.cpu()
allw = torch.cat([v[~torch.isnan(v)] for v in loc.values()]); q1, q2 = torch.quantile(allw, torch.tensor([1 / 3, 2 / 3]))
tab = BoundaryTable.fixed(n_steps, 2); starts, lens = table_items(tab, vc, 10)
offs = sorted((vc.off[e], vc.off[e] + vc.T2[e], e) for e in eps); st = starts.cpu().tolist(); z = torch.full((len(st),), float("nan")); k = 0
for i, s in enumerate(st):
    while k < len(offs) and s >= offs[k][1]: k += 1
    if k < len(offs) and offs[k][0] <= s: z[i] = loc[offs[k][2]][s - offs[k][0]]
hi = z > q2; lo = z < q1; mid = ~hi & ~lo; out = {}
for name in models:
    m = torch.load(f"{H}/ckpts/{env}/{name}/seed42/{name}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2); dmax = int(j.seg_d_max)
    errs, bases = [], []
    with torch.no_grad():
        for i in range(0, starts.numel(), 2048):
            emb, act = vc.span(starts[i:i + 2048], 10); h, c, _ = segment_states_and_actions(j, emb, act, torch.full_like(lens[i:i + 2048], 2), dmax)
            pred = j.predict(h[:, :3], c[:, :3]); errs.append(((pred[:, 0] - h[:, 1]) ** 2).mean(-1).float().cpu()); bases.append(((h[:, 1] - h[:, 0]) ** 2).mean(-1).float().cpu())
    err = torch.cat(errs); b = torch.cat(bases); rel = lambda msk: float(err[msk].mean() / b[msk].mean())
    out[name] = {"uncertain": rel(hi), "middle": rel(mid), "calm": rel(lo), "n": [int(hi.sum()), int(mid.sum()), int(lo.sum())]}
    print(f"{name:18s} length-2 relative error: uncertain {out[name]['uncertain']:.3f} | middle {out[name]['middle']:.3f} | calm {out[name]['calm']:.3f}", flush=True)
p = f"{H}/results/diag/cond_len2.json"; d = json.load(open(p)) if os.path.exists(p) else {}; d[env] = out; json.dump(d, open(p, "w"), indent=1); print("saved")
