"""Open-loop rollout error (Nov 5).  usage: diag_rollout.py ENV LEVEL ARM [ARM ...]
Are the dynamics better learned over the horizons the planner uses?  From real starts, the top level's predictor is rolled forward
k = 1..K held-length segments with the TRUE macro-actions but its OWN predicted states fed back (open loop, as in planning), and the
error against the true encoded state at each k is divided by the no-change baseline ||h_0 - h_k||^2.  Merges into results/diag/rollout.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; dev = "cuda" if torch.cuda.is_available() else "cpu"; env, level = sys.argv[1], int(sys.argv[2]); arms = sys.argv[3:]
HELD = int(os.environ.get("RO_HELD", 2)); K = int(os.environ.get("RO_K", 5))
cache = {("ant", 2): "l1_val.pt", ("pusht", 2): "pusht_l1_val.pt", ("cube", 2): "cube_l1_val.pt", ("fourroom", 2): "fourroom_l1_val.pt", ("ant", 3): "ant_l3_val.pt", ("pusht", 3): "pusht_l3_val.pt"}[(env, level)]
vc = Cache(f"{H}/l3cache/{cache}", dev); n_steps = {e: vc.T2[e] for e in vc.eps}; span = HELD * K + 1
tab = BoundaryTable.random_lengths(n_steps, {HELD: 1.0}, 123); out = f"{H}/results/diag/rollout.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(level)
    if not hasattr(j, "seg_d_max"): print("skip (not segmented)", arm); continue
    d_max = int(j.seg_d_max); starts, lens = table_items(tab, vc, span, n_segments=K); keep = (lens == HELD).all(1); starts = starts[keep]
    err = torch.zeros(K); base = torch.zeros(K); tf = torch.zeros(K); n = 0
    with torch.no_grad():
        for i in range(0, starts.numel(), 1024):
            emb, act = vc.span(starts[i:i + 1024], span); B = emb.shape[0]
            h, c, _ = segment_states_and_actions(j, emb, act, torch.full((B, K), HELD, device=dev, dtype=torch.long), d_max)    # h (B, K+1, D), c (B, K, D2)
            h, c = h.float(), c.float()
            Tmax = int(j.predictor.predictor.pos_embedding.shape[1]) if hasattr(j.predictor, "predictor") and hasattr(j.predictor.predictor, "pos_embedding") else 3   # the predictor's context window
            ctx = h[:, :1]
            for k in range(K):
                L = min(k + 1, Tmax); pred = j.predict(ctx[:, -L:], c[:, k + 1 - L:k + 1])[:, -1:]              # open loop: own predictions as context, sliding window
                err[k] += ((pred[:, 0] - h[:, k + 1]) ** 2).mean(-1).sum().cpu(); base[k] += ((h[:, 0] - h[:, k + 1]) ** 2).mean(-1).sum().cpu()
                ctx = torch.cat([ctx, pred], 1)
                tfp = j.predict(h[:, k + 1 - L:k + 1], c[:, k + 1 - L:k + 1])[:, -1]                           # teacher forced with the same window, for reference
                tf[k] += ((tfp - h[:, k + 1]) ** 2).mean(-1).sum().cpu()
            n += B
    r = {"env": env, "level": level, "held": HELD, "n": int(n), "open_loop_rel": (err / base).tolist(), "teacher_forced_rel": (tf / base).tolist(), "open_loop_abs": (err / n).tolist(), "baseline_abs": (base / n).tolist()}
    rep[f"{env}/L{level}/{arm}"] = r; print(f"{env}/L{level}/{arm}", json.dumps(r), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print("saved")
