"""Nov 29: does the length head organise the top-level action code by length?
For the same start state, encode the first segment at lengths 1, 2 and 3 (nested prefixes of the same behaviour).  Per model:
  same_over_other_L_L'  median distance between the codes of one behaviour at two lengths / median distance between two behaviours at one length
  len_dir_consistency   |mean(c3 - c2)| / mean|c3 - c2| : 1 if a length change moves every code the same way, near 0 if it moves them at random
  len_dir_cos_12_23     cosine between the mean (c2 - c1) and the mean (c3 - c2)
  same_over_other_noaxis  the first ratio for lengths 2 and 3 after the shared length direction is projected out
  len_knn_acc           held-out accuracy of a 15-nearest-neighbour read-out of the length from the code (chance 1/3)
Usage: diag_lenaxis.py <env> <arm> ..."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, arms = sys.argv[1], sys.argv[2:]; torch.manual_seed(0); N = int(os.environ.get("LA_N", 2048)); SPAN = 13 if sys.argv[1] == "droid" else 10; LENS = (2, 3, 4) if sys.argv[1] == "droid" else (1, 2, 3)
vc = Cache(f"{H}/l3cache/" + {"ant": "l1_val.pt", "fourroom": "fourroom_l1_val.pt", "pusht": "pusht_l1_val.pt", "cube": "cube_l1_val.pt", "droid": "droid_l1_val.pt"}[env], "cpu")
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= SPAN]; rng.shuffle(eps); it = []
for e in eps:
    ks = np.arange(0, vc.T2[e] - SPAN + 1, 2)
    for k in rng.choice(ks, min(4, len(ks)), replace=False): it.append(vc.off[e] + int(k))
rng.shuffle(it); starts = torch.as_tensor(it[:N], dtype=torch.long); print(env, "starts", len(starts), flush=True)
out = f"{H}/results/diag/lenaxis_{env}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
md = lambda v: float(v.median())
for arm in arms:
    if arm in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); e2, a2 = vc.span(starts, SPAN); c = {}
        with torch.no_grad():
            for L in LENS:
                if L > d_max: continue
                _, _, lat = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], 3), L, dtype=torch.long), d_max); c[L] = lat[:, 0].float()
        sd = torch.cat(list(c.values())).std(0) + 1e-6; c = {L: v / sd for L, v in c.items()}; perm = torch.randperm(len(starts)); r = {"d_max": d_max, "n": len(starts), "lengths": sorted(c)}
        for La, Lb in [(1, 2), (2, 3), (1, 3), (3, 4), (2, 4)]:
            if La in c and Lb in c: r[f"same_over_other_{La}_{Lb}"] = md((c[La] - c[Lb]).norm(dim=-1)) / md((c[La] - c[La][perm]).norm(dim=-1))
        if 2 in c and 3 in c:
            d = c[3] - c[2]; mu = d.mean(0); r["len_dir_consistency"] = float(mu.norm() / d.norm(dim=-1).mean()); u = mu / mu.norm()
            P = lambda v: v - (v @ u)[:, None] * u[None]; r["same_over_other_noaxis"] = md((P(c[2]) - P(c[3])).norm(dim=-1)) / md((P(c[2]) - P(c[2])[perm]).norm(dim=-1))
            if 1 in c: m12 = (c[2] - c[1]).mean(0); r["len_dir_cos_12_23"] = float(torch.dot(m12, mu) / (m12.norm() * mu.norm()))
        if len(c) > 1:
            X = torch.cat([c[L] for L in sorted(c)]); y = torch.cat([torch.full((len(c[L]),), L) for L in sorted(c)]); half = torch.arange(len(starts)) < len(starts) // 2
            tr = torch.cat([half] * len(c)); D = torch.cdist(X[~tr], X[tr]); nn = D.topk(15, largest=False).indices; votes = y[tr][nn]
            pred = torch.stack([(votes == L).sum(1) for L in sorted(c)], 1).argmax(1); r["len_knn_acc"] = float((torch.as_tensor(sorted(c))[pred] == y[~tr]).float().mean()); r["chance"] = 1 / len(c)
        rep[arm] = r; json.dump(rep, open(out, "w"), indent=1); print(arm, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    except Exception as ex:
        import traceback; traceback.print_exc(); print("FAIL", arm, repr(ex)[:300], flush=True)
