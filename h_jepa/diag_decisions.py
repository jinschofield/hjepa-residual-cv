"""Same (start, goal), same planner (GD over K=2 stride-2 macro-actions, AdamW, 90 its): what waypoint does each level-3 predictor
propose?  Per predictor: distance of the proposed first waypoint from the start, to the goal, to the real trajectory's state 2 steps
on, and to the nearest real level-3 state in the validation set (manifold distance); and the fraction of pairs where the waypoint is
closer to the goal than the real next state (ambition beyond the demonstration)."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from segmentation import BoundaryTable
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = "cuda"; K = 2; D = 2; N = 1500; ITS = 90; LR = 0.1
vc = Cache(f"{H}/l3cache/val.pt", dev); span = 1 + K * D
starts_all = torch.tensor([vc.off[ep] + int(b) for ep, bb in BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, D).bounds.items() for b in bb if b + span <= vc.T2[ep]], device=dev)
g = torch.Generator(device=dev); g.manual_seed(1); starts = starts_all[torch.randperm(len(starts_all), device=dev, generator=g)[:N]]
lens = torch.full((N, K), D, device=dev, dtype=torch.long); emb, act = vc.span(starts, span); rep = {}
bank_idx = torch.randperm(vc.emb.shape[0], device=dev, generator=g)[:60000]
ARMS = sys.argv[1:] or ["l3_fixed2", "l3_rule13", "l3_split2", "l3_split_rand"]
for arm in ARMS:
    j3 = torch.load(f"{H}/ckpts/ant/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval().get_level(3)
    for p in j3.parameters(): p.requires_grad_(False)
    with torch.no_grad():
        h, c_true, a_true = segment_states_and_actions(j3, emb, act, lens, int(j3.seg_d_max)); dur = j3.dur_embed((lens.float() / j3.seg_d_max)[..., None]); goal = h[:, -1]
        bank = j3.encoder.encode_info({"x": vc.emb[bank_idx].float()[:, None]}, key="x")["embed"].reshape(len(bank_idx), -1)   # real level-3 states (manifold)
    def rollout(a):
        c = j3.action_embed(a) + dur; hist = h[:, :1]
        for k in range(K): p = j3.predict(hist[:, -3:], c[:, max(0, k - 2):k + 1])[:, -1:]; hist = torch.cat([hist, p], 1)
        return hist
    a = torch.zeros_like(a_true, requires_grad=True); opt = torch.optim.AdamW([a], lr=LR)
    for it in range(ITS):
        loss = ((rollout(a)[:, -1] - goal) ** 2).mean(-1).sum(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        traj = rollout(a); w = traj[:, 1]; real_next = h[:, 1]
        d_start = ((w - h[:, 0]) ** 2).mean(-1); d_goal = ((w - goal) ** 2).mean(-1); d_real = ((w - real_next) ** 2).mean(-1); real_to_goal = ((real_next - goal) ** 2).mean(-1)
        dm = torch.cdist(w, bank).min(1).values ** 2 / w.shape[-1]; dm_real = torch.cdist(real_next, bank[:20000]).kthvalue(2, dim=1).values ** 2 / w.shape[-1]
        rep[arm] = dict(waypoint_from_start=float(d_start.mean()), waypoint_to_goal=float(d_goal.mean()), real_next_to_goal=float(real_to_goal.mean()),
                        frac_waypoint_closer_to_goal_than_real=float((d_goal < real_to_goal).float().mean()), waypoint_to_real_next=float(d_real.mean()),
                        waypoint_manifold_dist=float(dm.mean()), real_state_manifold_dist=float(dm_real.mean()), manifold_ratio=float(dm.mean() / dm_real.mean()),
                        norm_scale_start_to_goal=float(((h[:, 0] - goal) ** 2).mean(-1).mean()))
    print(arm, json.dumps(rep[arm]), flush=True)
_f = f"{H}/results/diag/decisions.json"; _old = json.load(open(_f)) if os.path.exists(_f) else {}; _old.update(rep); json.dump(_old, open(_f, "w"), indent=1); print("saved (merged)")
