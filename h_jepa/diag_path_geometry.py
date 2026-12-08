"""Path geometry of the level-2 latent along real level-1 trajectories (Nov 5).  usage: diag_path_geometry.py ENV ARM [ARM ...]
The lower level plans toward a level-2 waypoint by projecting its own predicted states up through E2 and minimising the distance to the
waypoint.  That only works if moving along a real trajectory moves the E2 image monotonically toward where the trajectory ends.
For every level-1 step t and span k in {2, 3}: A = E2(z_t), M = E2(z_{t+1}), B = E2(z_{t+k}).
  monotone  : share of (t, k) with |M - B| < |A - B|          (the first step brings the image closer to the end)
  ratio     : mean |M - B| / |A - B|                           (ideal for k = 2 on a straight path: 0.5)
  detour    : mean (|A - M| + |M - B|) / |A - B|               (1 = collinear; large = the intermediate state is off the line)
  stepshare : mean |A - M| / |A - B| for k = 2                 (0.5 = the first step covers half the latent distance)
Merges into results/diag/path_geometry.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
H = os.environ["HJEPA_HOME"]; dev = "cuda" if torch.cuda.is_available() else "cpu"; env = sys.argv[1]; arms = sys.argv[2:]
CACHE = {"ant": "l1_val.pt", "pusht": "pusht_l1_val.pt", "cube": "cube_l1_val.pt", "fourroom": "fourroom_l1_val.pt"}[env]
vc = Cache(f"{H}/l3cache/{CACHE}", dev); out = f"{H}/results/diag/path_geometry.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2)
    res = {k: {"mono": [], "ratio": [], "detour": [], "stepshare": []} for k in (2, 3)}
    with torch.no_grad():
        for ep in vc.eps:
            emb, _ = vc.episode(ep); h = j.encoder.encode_info({"x": emb[None]}, key="x")["embed"].view(emb.shape[0], -1).float()
            for k in (2, 3):
                if h.shape[0] <= k: continue
                A, M, B = h[:-k], h[1:-k + 1], h[k:]
                am, mb, ab = (A - M).norm(dim=1), (M - B).norm(dim=1), (A - B).norm(dim=1).clamp_min(1e-6)
                res[k]["mono"].append((mb < ab).float().mean().item()); res[k]["ratio"].append((mb / ab).mean().item()); res[k]["detour"].append(((am + mb) / ab).mean().item()); res[k]["stepshare"].append((am / ab).mean().item())
    r = {"env": env, **{f"k{k}_{name}": float(np.mean(v)) for k in (2, 3) for name, v in res[k].items()}, "episodes": len(vc.eps)}
    rep[f"{env}/{arm}"] = r; print(f"{env}/{arm}", json.dumps(r), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print("saved")
