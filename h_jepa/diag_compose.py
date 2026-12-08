"""Composition probe (Oct 26 Q14 follow-up): does a stationary level 2 compound less under open-loop composition?
usage: diag_compose.py ENV ARM [ARM ...]  (level-2 models on the frozen level 1; reads the level-1 validation cache)
For 3 consecutive fixed-length-2 segments: teacher-forced one-step error e_tf[k] (true start state each step) against open-loop error e_ol[k]
(the predictor's own output fed back), both relative to the no-change baseline ||h_{k} - h_0||^2 in the arm's own embedding.
Factored models: full prediction = h + Delta(u, 2) + eps.  Merges into results/diag/compose.json."""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = os.environ.get("PL_DEV", "cuda"); env, arms = sys.argv[1], sys.argv[2:]
vc = Cache(f"{H}/l3cache/{'l1_val.pt' if env == 'ant' else 'pusht_l1_val.pt'}", dev); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
out = f"{H}/results/diag/compose.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    starts, lens = table_items(vt, vc, 1 + 3 * 2); fact = bool(getattr(j, "factored", False))
    tf, ol, base = [torch.zeros(3) for _ in range(3)]; n = 0
    with torch.no_grad():
        for i in range(0, starts.numel(), 1024):
            emb, act = vc.span(starts[i:i + 1024], 1 + 3 * 2); L = lens[i:i + 1024]
            h, c, u = segment_states_and_actions(j, emb, act, L, d_max)                                  # (B,4,D), (B,3,D), (B,3,4)
            p = j.predict(h[:, :3], c[:, :3])
            if fact: p = h[:, :3] + j.action_effect(u, L) + p
            e_tf = ((p - h[:, 1:4]) ** 2).mean(-1).float()                                              # (B,3)
            hist = h[:, :1]; e_ol = []
            for k in range(3):
                q = j.predict(hist, c[:, :k + 1])[:, -1]
                if fact: q = hist[:, -1] + j.action_effect(u[:, k], L[:, k]) + q
                e_ol.append(((q - h[:, k + 1]) ** 2).mean(-1).float()); hist = torch.cat([hist, q[:, None]], 1)
            e_ol = torch.stack(e_ol, 1); b = ((h[:, 1:4] - h[:, :1]) ** 2).mean(-1).float()
            tf += e_tf.sum(0).cpu(); ol += e_ol.sum(0).cpu(); base += b.sum(0).cpu(); n += h.shape[0]
    tf, ol, base = tf / n, ol / n, base / n
    r = {"env": env, "factored": fact, "n": n, "teacher_forced_rel": (tf / base).tolist(), "open_loop_rel": (ol / base).tolist(), "open_over_tf": (ol / tf).tolist(),
         "teacher_forced_raw": tf.tolist(), "open_loop_raw": ol.tolist(), "copy_raw": base.tolist()}
    rep[f"{env}/{arm}"] = r; print(f"{env}/{arm}", json.dumps({k: ([round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in r.items()}), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); prev = json.load(open(out)) if os.path.exists(out) else {}; prev.update(rep); json.dump(prev, open(out, "w"), indent=1); print("saved (merged)")
