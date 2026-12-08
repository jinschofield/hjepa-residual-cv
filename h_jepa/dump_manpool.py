"""Dec 6: the pool of real level-2 states for the planner's MANCOST term (hierarchical_solver.py).  CPU.  Validation cache only; nothing trained.
Saves ckpts/<env>/<arm>/seed42/man_pool.pt: pool (1500 real states in the arm's own state space), nn0 (median distance from a real state to the
nearest other pool state), ref (largest median nearest-pool distance / nn0 over the 8 steps of open-loop rollouts of TRUE plans).
usage: dump_manpool.py ENV ARM [ARM ...]"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, arms = sys.argv[1], sys.argv[2:]; K = 8; NP = int(os.environ.get("MAN_NPOOL", 1500))
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt'}.get(env, env + '_l1_val.pt') }", "cpu"); vt = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"; m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
    de2 = j.dur_embed(torch.full((1, 1, 1), 2.0 / d_max)).float()
    def rollout(h_, a_):
        hs, cur = [], h_
        for k in range(a_.shape[1]):
            e_ = j.predict(cur[:, None], j.action_embed(a_[:, k][:, None]).float() + de2)[:, 0]
            cur = e_ if not fact else j.factored_combine(cur[:, None], a_[:, k][:, None], torch.full((cur.shape[0], 1), 2.0), e_[:, None])[:, 0]
            hs.append(cur)
        return torch.stack(hs, 1)
    starts, lens = table_items(vt, vc, 1 + K * 2, n_segments=K); idx = torch.randperm(starts.numel(), generator=torch.Generator().manual_seed(0))[:3000]
    emb, act = vc.span(starts[idx], 1 + K * 2)
    n_ = int(idx.numel()); A_, B_ = (2400, 2700) if n_ >= 3000 else (int(0.8 * n_), int(0.9 * n_))            # Dec 7: small validation caches (Push-T, Cube) have fewer than 3000 windows; same 80 / 10 / 10 split
    print(arm, "windows", n_, "split", A_, B_, flush=True)
    with torch.no_grad():
        hW, _, aW = segment_states_and_actions(j, emb, act, lens[idx], d_max); hW, aW = hW.float(), aW.float()
        X = hW[:A_].reshape(-1, hW.shape[-1]); pool = X[torch.randperm(len(X), generator=torch.Generator().manual_seed(1))[:NP]]
        dd = torch.cdist(X[torch.randperm(len(X), generator=torch.Generator().manual_seed(2))[:2000]], pool); dd[dd < 1e-4] = float("inf"); nn0 = float(dd.min(1).values.median())
        base = rollout(hW[A_:B_, 0], aW[A_:B_]); om = torch.cdist(base.reshape(-1, base.shape[-1]), pool).min(1).values.view(base.shape[:-1]) / nn0; ref = float(om.median(0).values.max())
        real = torch.cdist(hW[B_:, 1:].reshape(-1, hW.shape[-1]), pool).min(1).values / nn0
    torch.save({"pool": pool, "nn0": nn0, "ref": ref}, f"{H}/ckpts/{env}/{arm}/seed42/" + os.environ.get("MAN_NAME", "man_pool.pt"))
    print(arm, "pool", tuple(pool.shape), "nn0 %.3f ref %.2f | held-out real states %.2f (median), true-plan rollouts per step %s" % (nn0, ref, float(real.median()), [round(float(x), 2) for x in om.median(0).values]), flush=True)
print("done")
