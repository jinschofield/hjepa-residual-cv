"""Dec 5: errors of composition, plain against the fixes.  CPU.  usage: diag_compose2.py ENV ARM [ARM ...]
For K consecutive fixed-length-2 segments (K = COMPOSE_K, default 6) from the validation cache: teacher-forced one-step error (true start state
each step) against open-loop error (the predictor's own output fed back), both relative to the no-change baseline ||h_k - h_0||^2 in the arm's own
embedding.  Factored models go through factored_combine, so resid = state + eps.  Merges into results/diag/compose2.json."""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = "cpu"; env, arms = sys.argv[1], sys.argv[2:]; K = int(os.environ.get("COMPOSE_K", 6)); torch.manual_seed(0); W = int(os.environ.get("COMPOSE_CTX", 3))
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt'}.get(env, env + '_l1_val.pt') }", dev); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
out = f"{H}/results/diag/compose2.json"; rep = {}
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    starts, lens = table_items(vt, vc, 1 + K * 2, n_segments=K); fact = bool(getattr(j, "factored", False))
    if starts.numel() > 4000: idx = torch.randperm(starts.numel())[:4000]; starts, lens = starts[idx], lens[idx]
    tf, ol, base = [torch.zeros(K) for _ in range(3)]; n = 0
    with torch.no_grad():
        for i in range(0, starts.numel(), 512):
            emb, act = vc.span(starts[i:i + 512], 1 + K * 2); L = lens[i:i + 512]
            h, c, u = segment_states_and_actions(j, emb, act, L, d_max)
            p = torch.stack([j.predict(h[:, max(0, k - W + 1):k + 1], c[:, max(0, k - W + 1):k + 1])[:, -1] for k in range(K)], 1)   # the predictor's context holds W states
            if fact: p = j.factored_combine(h[:, :K], u, L, p)
            e_tf = ((p - h[:, 1:K + 1]) ** 2).mean(-1).float()
            hist = h[:, :1]; e_ol = []
            for k in range(K):
                q = j.predict(hist[:, -W:], c[:, max(0, k - W + 1):k + 1])[:, -1]
                if fact: q = j.factored_combine(hist[:, -1], u[:, k], L[:, k], q)
                e_ol.append(((q - h[:, k + 1]) ** 2).mean(-1).float()); hist = torch.cat([hist, q[:, None]], 1)
            e_ol = torch.stack(e_ol, 1); b = ((h[:, 1:K + 1] - h[:, :1]) ** 2).mean(-1).float()
            tf += e_tf.sum(0); ol += e_ol.sum(0); base += b.sum(0); n += h.shape[0]
    tf, ol, base = tf / n, ol / n, base / n
    r = {"env": env, "factored": fact, "mode": getattr(j, "factored_mode", None), "n": n, "K": K, "teacher_forced_rel": (tf / base).tolist(), "open_loop_rel": (ol / base).tolist(), "open_over_tf": (ol / tf).tolist()}
    rep[f"{env}/{arm}"] = r; print(f"{env}/{arm}", json.dumps({k: ([round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in r.items()}), flush=True)
prev = json.load(open(out)) if os.path.exists(out) else {}; prev.update(rep); json.dump(prev, open(out, "w"), indent=1); print("saved (merged)")
