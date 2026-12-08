"""Nov 29: is the length axis of the action code a "go further" knob for the planner?
The planner holds the duration input at 2 and searches over the code.  Take real length-2 codes a from start h0.  u = mean(code at length 3 - code at length 2).
  move_ratio_axis    median |f(h0, a + u) - h0| / median |f(h0, a) - h0|, duration input held at 2
  move_ratio_rand    the same for a random direction of the same size (mean of 8 directions)
  toward3_axis       median |f(h0, a + u) - h3| / median |f(h0, a) - h3| : below 1 means the shifted code predicts the state 3 steps ahead better
  toward3_rand       the same for random directions
  real_ratio         median |h3 - h0| / median |h2 - h0| in the data
Usage: diag_lenknob.py <env> <arm> ..."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, arms = sys.argv[1], sys.argv[2:]; torch.manual_seed(0); N = int(os.environ.get("LA_N", 1024)); SPAN = 10
vc = Cache(f"{H}/l3cache/" + {"ant": "l1_val.pt", "fourroom": "fourroom_l1_val.pt", "pusht": "pusht_l1_val.pt", "cube": "cube_l1_val.pt"}[env], "cpu")
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= SPAN]; rng.shuffle(eps); it = []
for e in eps:
    ks = np.arange(0, vc.T2[e] - SPAN + 1, 2)
    for k in rng.choice(ks, min(4, len(ks)), replace=False): it.append(vc.off[e] + int(k))
rng.shuffle(it); starts = torch.as_tensor(it[:N], dtype=torch.long); print(env, "starts", len(starts), flush=True)
out = f"{H}/results/diag/lenknob_{env}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(v.median())
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        if d_max < 3: print("skip (d_max < 3)", arm, flush=True); continue
        dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float(); e2, a2 = vc.span(starts, SPAN)
        def step(h, a):
            e_ = j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur_emb)[:, 0]
            return e_ if not fact else j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), e_[:, None])[:, 0]
        with torch.no_grad():
            h2, _, l2 = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], 3), 2, dtype=torch.long), d_max)
            h3, _, l3 = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], 3), 3, dtype=torch.long), d_max)
            h0, hs2, hs3, a, a3 = h2[:, 0].float(), h2[:, 1].float(), h3[:, 1].float(), l2[:, 0].float(), l3[:, 0].float(); u = (a3 - a).mean(0)
            base = step(h0, a); mv0 = md((base - h0).norm(dim=-1)); t30 = md((base - hs3).norm(dim=-1)); t20 = md((base - hs2).norm(dim=-1))
            r = {"d_max": d_max, "n": len(starts), "u_norm_over_code_std": float(u.norm() / a.std(0).norm()), "real_ratio": md((hs3 - h0).norm(dim=-1)) / md((hs2 - h0).norm(dim=-1)), "pred2_err_over_move": t20 / md((hs2 - h0).norm(dim=-1))}
            for t in (1.0, 2.0, -1.0):
                p = step(h0, a + t * u); r[f"move_ratio_axis_{t:g}"] = md((p - h0).norm(dim=-1)) / mv0; r[f"toward3_axis_{t:g}"] = md((p - hs3).norm(dim=-1)) / t30
            p_own = step(h0, a3); r["move_ratio_own3"] = md((p_own - h0).norm(dim=-1)) / mv0; r["toward3_own3"] = md((p_own - hs3).norm(dim=-1)) / t30
            mr, tr = [], []
            for _ in range(8):
                v = torch.randn_like(u); v = v - (v @ u) / (u @ u) * u; v = v / v.norm() * u.norm(); p = step(h0, a + v); mr.append(md((p - h0).norm(dim=-1)) / mv0); tr.append(md((p - hs3).norm(dim=-1)) / t30)
            r["move_ratio_rand"] = float(np.mean(mr)); r["toward3_rand"] = float(np.mean(tr))
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print(arm, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    except Exception as ex:
        import traceback; traceback.print_exc(); print("FAIL", arm, repr(ex)[:300], flush=True)
