"""Dec 6: is the planner's distance proportional to how far apart two states really are, in every environment?  CPU, validation windows only.
For two real level-2 states k segments apart on the same trajectory: d(k) = median |z_t - z_{t+k}|^2 / median |z_i - z_j|^2 over random pairs
(1 = as far as two random states; the planner's score is this squared distance to the goal).  Also the rank correlation of the distance with k
for k >= 3 (does the score still order far states?).   usage: diag_timedist.py ENV TAG ARM [ARM ...]"""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, tag, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt'}.get(env, env + '_l1_val.pt') }", "cpu"); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
out = f"{H}/results/diag/timedist_{env}_{tag}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}
def rank(x): r = torch.empty_like(x); r[x.argsort()] = torch.arange(len(x), dtype=x.dtype); return r
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); r = {}
    for K in (24, 16, 8):
        try:
            starts, lens = table_items(vt, vc, 1 + K * 2, n_segments=K)
            if starts.numel() < 50: continue
            idx = torch.randperm(starts.numel(), generator=torch.Generator().manual_seed(0))[:1500]; emb, act = vc.span(starts[idx], 1 + K * 2)
            with torch.no_grad(): hW = segment_states_and_actions(j, emb, act, lens[idx], d_max)[0].float()
        except Exception as ex: print("K", K, "failed", repr(ex)[:120], flush=True); continue
        n = hW.shape[0]; perm = torch.roll(torch.arange(n), n // 2); rnd = float(((hW[:, 0] - hW[perm, K // 2]) ** 2).sum(-1).median())
        dk = [float(((hW[:, 0] - hW[:, k]) ** 2).sum(-1).median()) / rnd for k in range(1, K + 1)]
        ks = torch.arange(3, K + 1).repeat(n).float(); ds = ((hW[:, :1] - hW[:, 3:]) ** 2).sum(-1).reshape(-1)
        rho = float(torch.corrcoef(torch.stack([rank(ks + 1e-3 * torch.rand(len(ks))), rank(ds)]))[0, 1])
        r[str(K)] = {"n": n, "d": dk, "rho_k3": rho}; print(arm, "K=%d n=%d rho(k>=3)=%.2f" % (K, n, rho), [round(x, 2) for x in dk], flush=True)
    rep[arm] = r; json.dump(rep, open(out, "w"), indent=1)
print("done", flush=True)
