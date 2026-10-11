"""Why do mixed-length-trained level-3 predictors plan better at the fixed stride?
D1  off-grid generalisation: open-loop stride-2 rollout error (k = 1..5) on the validation cache from EVEN starting level-2 steps
    (the fixed-2 model's training phase) vs ODD ones (never a training start for fixed 2), per predictor.
D2  optimisation landscape: GD iterations per planning call and level, read from the evaluations' solve records."""
import glob, json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = "cuda"; K = 5; span = 1 + 2 * K; rep = {}
vc = Cache(f"{H}/l3cache/val.pt", dev)
def starts_with_phase(phase):
    return torch.tensor([vc.off[e] + t for e in vc.eps for t in range(phase, vc.T2[e] - span + 1, 2)], device=dev)
S = {"even": starts_with_phase(0), "odd": starts_with_phase(1)}; lens = None
with torch.no_grad():
    for arm in ["l3_fixed2", "l3_rule13", "l3_split2", "l3_split_rand", "l3_fixed1"]:
        j3 = torch.load(f"{H}/ckpts/ant/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval().get_level(3)
        d = max(2, int(j3.seg_d_max)) if int(j3.seg_d_max) >= 2 else 1
        out = {}
        for ph, st in S.items():
            errs_all = []
            for i in range(0, len(st), 2048):
                s = st[i:i + 2048]; emb, act = vc.span(s, span)
                if int(j3.seg_d_max) >= 2:
                    L = torch.full((len(s), K), 2, device=dev, dtype=torch.long); h, c, _ = segment_states_and_actions(j3, emb, act, L, int(j3.seg_d_max))
                else:                                   # fixed-1 model: two length-1 steps per stride-2 segment
                    L = torch.full((len(s), 2 * K), 1, device=dev, dtype=torch.long); h1, c1, _ = segment_states_and_actions(j3, emb, act, L, 1)
                    h = h1[:, ::2]; c = None
                hist = h[:, :1]; errs = []
                for k in range(K):
                    if c is not None: p = j3.predict(hist[:, -3:], c[:, max(0, k - 2):k + 1])[:, -1:]
                    else:
                        q = j3.predict(hist[:, -3:], c1[:, max(0, 2 * k - 2):2 * k + 1])[:, -1:]; hist2 = torch.cat([hist, q], 1); p = j3.predict(hist2[:, -3:], c1[:, max(0, 2 * k - 1):2 * k + 2])[:, -1:]
                    hist = torch.cat([hist, p], 1); errs.append(((p[:, 0] - h[:, k + 1]) ** 2).mean(-1))
                errs_all.append(torch.stack(errs, 1))
            out[ph] = [float(v) for v in torch.cat(errs_all).mean(0)]
        out["odd_over_even_k1"] = out["odd"][0] / out["even"][0]; out["odd_over_even_k5"] = out["odd"][4] / out["even"][4]
        rep[arm] = out; print("D1", arm, json.dumps(out), flush=True)
# D2: GD iterations per level from solve records
d2 = {}
for run in ["l3_fixed2", "l3_rule13_fd2", "l3_split2_fd2", "l3_split_rand", "l3_rule13_hfix", "l3_split2_hfix"]:
    it = {1: [], 2: [], 3: []}
    for f in glob.glob(f"{H}/results/{run}/ant_l3/p*/chunks/tasks_*.json"):
        for r in json.load(open(f)).get("solve_records", []): it[int(r["level"])].extend(r["n_iters"])
    d2[run] = {f"level{L}_mean_iters": (float(np.mean(v)) if v else None) for L, v in it.items()}; d2[run]["calls"] = len(it[3])
    print("D2", run, json.dumps(d2[run]), flush=True)
json.dump({"D1_offgrid": rep, "D2_gd_iters": d2}, open(f"{H}/results/diag/why2.json", "w"), indent=1); print("saved")
