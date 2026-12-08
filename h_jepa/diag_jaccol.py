"""Per-raw-dimension effect of the level-2 action (Nov 27)."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; dev = "cpu"; env = sys.argv[1]; arms = sys.argv[2:]
G = int(os.environ.get("BP_GRID", 9)); N = int(os.environ.get("BP_N", 96)); torch.manual_seed(0)
vc = Cache(os.environ.get("BP_CACHE") or f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", dev); n_steps = {e: vc.T2[e] for e in vc.eps}
tab = BoundaryTable.random_lengths(n_steps, {2: 1.0}, 123)
out = f"{H}/results/diag/{os.environ.get('BP_OUT', 'bypass.json')}"


# Nov 27: the effect of each RAW action dimension (Jacobian column norms) next to the effect of each singular direction, and how closely
# the weakest direction lines up with one raw dimension.  One output file per environment: results/diag/jaccol_<env>.json.
out = f"{H}/results/diag/jaccol_{env}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
for arm in arms:
    if f"{env}/{arm}" in rep: continue
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    try:
        m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        for p in m.parameters(): p.requires_grad_(False)
        dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
        def step(h, a):
            eps = j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur_emb)[:, 0]
            if not fact: return eps
            return j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), eps[:, None])[:, 0]
        starts, lens = table_items(tab, vc, 3 * 2 + 2); rng = np.random.default_rng(0); pick = torch.as_tensor(rng.choice(starts.numel(), min(N, starts.numel()), replace=False))
        emb, act = vc.span(starts[pick], 3 * 2 + 2)
        with torch.no_grad():
            h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 3), 2, dtype=torch.long), d_max)
            h0, a_star = h[:, 0].float(), lat[:, 0].float()
        with torch.no_grad():
            big = torch.as_tensor(rng.choice(starts.numel(), min(4096, starts.numel()), replace=False)); e2, a2 = vc.span(starts[big], 3 * 2 + 2)
            _, _, LAT = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], 3), 2, dtype=torch.long), d_max); LAT = LAT[:, 0].float()
        rangev = (LAT.quantile(0.99, 0) - LAT.quantile(0.01, 0)).clamp_min(1e-6)
        cols, svs, align = [], [], []
        for s in range(min(48, h0.shape[0])):
            J = torch.autograd.functional.jacobian(lambda a: step(h0[s][None], a[None])[0], a_star[s]) * rangev[None]
            U, Sv, Vh = torch.linalg.svd(J, full_matrices=False); cols.append(J.norm(dim=0).numpy()); svs.append(Sv.numpy()); align.append(float(Vh[-1].abs().max()))
        cols = np.array(cols); svs = np.array(svs); srt = np.sort(cols, 1)[:, ::-1]
        r = {"col_norm_mean": [float(x) for x in cols.mean(0)], "col_sorted_mean": [float(x) for x in srt.mean(0)], "col_ratio_median": float(np.median(srt[:, 0] / np.maximum(srt[:, -1], 1e-9))),
             "sv_mean": [float(x) for x in svs.mean(0)], "sv_ratio_median": float(np.median(svs[:, 0] / np.maximum(svs[:, -1], 1e-9))), "weakest_dir_axis_alignment": float(np.mean(align)), "n": int(len(cols))}
        rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1); print(f"{env}/{arm}", json.dumps(r), flush=True)
    except Exception as e: print("ERR", arm, repr(e)[:200], flush=True)
print("saved")
