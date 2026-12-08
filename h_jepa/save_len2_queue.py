"""Dec 6: save a replacement action queue for the top level made of LENGTH-2 codes only (QUEUE_OVERRIDE in hierarchical_solver.py).
Codes come from TRAINING episodes (the same split the model's own queue was filled from), encoded at segment length 2, as many as the
model's stored queue holds.  The planner's starting codes and clip box are taken from the queue, so with this override a
variable-length model can only use codes from length-2 segments.  CPU only.
Usage: save_len2_queue.py <env> <arm> ...   ->  ckpts/<env>/<arm>/seed42/len2_queue.pt = {codes (N, A), n_model_queue, decoded}"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, arms = sys.argv[1], sys.argv[2:]; torch.manual_seed(0); NSEG = 4
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_train.pt', 'fourroom': 'fourroom_l1_train.pt', 'pusht': 'pusht_l1_train.pt', 'cube': 'cube_l1_train.pt'}[env] }", "cpu")
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps)
for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip", arm, flush=True); continue
    j = torch.load(ck, map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max)
    q = j.get_latent_action_queue(); n = int(q.shape[0]) if torch.is_tensor(q) and q.numel() > 0 else 4096
    it = []
    for e in eps:
        ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(2, len(ks)), replace=False): it.append(vc.off[e] + int(k))
        if len(it) * NSEG >= n: break
    st = torch.as_tensor(it, dtype=torch.long); codes = []
    with torch.no_grad():
        for c in range(0, len(st), 500):
            e2, a2 = vc.span(st[c:c + 500], 2 * NSEG + 2); _, _, la = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max); codes.append(la.float().reshape(-1, la.shape[-1]))
    codes = torch.cat(codes)[:n]
    p = f"{H}/ckpts/{env}/{arm}/seed42/len2_queue.pt"; torch.save({"codes": codes, "n_model_queue": n, "arm": arm, "source": "training split, length 2"}, p)
    print("saved", p, tuple(codes.shape), "model queue", n, "| queue box width", [round(float(x), 2) for x in (torch.quantile(q.float(), 0.98, 0) - torch.quantile(q.float(), 0.02, 0))] if torch.is_tensor(q) and q.numel() else None,
          "| length-2 box width", [round(float(x), 2) for x in (torch.quantile(codes, 0.98, 0) - torch.quantile(codes, 0.02, 0))], flush=True)
print("done", flush=True)
