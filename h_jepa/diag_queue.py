"""Nov 30: the top-level action queue of the fixed-stride models: the planner's clip bounds and how often real actions sit near them."""
import json, os, sys, torch
H = os.environ["HJEPA_HOME"]; out = {}
for env, arm in [("ant", "l2o_fixed2"), ("fourroom", "fourroom_l2o_fixed2"), ("pusht", "pusht_l2o_fixed2"), ("cube", "cube_l2o_fixed2")]:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).eval(); q = m.get_level(2).get_latent_action_queue()
    if q is None: print(env, "no queue"); continue
    q = q.detach().float(); lo, hi = torch.quantile(q, 0.02, 0), torch.quantile(q, 0.98, 0); mid, half = (lo + hi) / 2, (hi - lo) / 2
    sub = q[torch.randperm(q.shape[0])[:2048]]; d = torch.cdist(sub, q); d[d == 0] = float("inf")
    r = dict(n=int(q.shape[0]), dim=int(q.shape[1]), lo=[round(float(x), 2) for x in lo], hi=[round(float(x), 2) for x in hi], std=[round(float(x), 2) for x in q.std(0)],
             real_abs_gt_095=float((q.abs() > 0.95).float().mean()), real_within5pct_of_clip=float((((q - mid) / half).abs() > 0.95).float().mean()),
             real_actions_with_2plus_at_clip=float(((((q - mid) / half).abs() > 0.95).sum(1) >= 2).float().mean()), nn_gap=float(d.min(1).values.mean()), box_diag=float((hi - lo).norm()))
    out[env] = r; print(env, json.dumps(r), flush=True)
json.dump(out, open(f"{H}/results/diag/queue_stats.json", "w"), indent=1)
