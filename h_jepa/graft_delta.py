"""Post-hoc graft (Nov 25): add a state-free path Delta(u, l) to a trained PLAIN level 2 without touching its weights.
usage: graft_delta.py ENV ARM [ARM ...]   Delta is fitted on length-2 training segments to the plain model's one-step residual
hg - predict(h0, c(a*)); the grafted model predicts  Delta(u, l) + predict(h, c)  (factored_mode 'noskip').  Writes the held-2 twin
<ARM>_graft_fd2 and merges fit statistics and the action Jacobian's singular values into results/diag/graft.json."""
import json, os, shutil, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; torch.manual_seed(0)
cf = {'ant': 'l1', 'pusht': 'pusht_l1', 'cube': 'cube_l1', 'fourroom': 'fourroom_l1'}[env]
def segs(cache_path, n):
    c = Cache(cache_path, "cpu"); tab = BoundaryTable.random_lengths({e: c.T2[e] for e in c.eps}, {2: 1.0}, 7); starts, _ = table_items(tab, c, 8)
    pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(n, starts.numel()), replace=False)); return c.span(starts[pick], 8)
tr = segs(f"{H}/l3cache/{cf}_train.pt", 40000); va = segs(f"{H}/l3cache/{cf}_val.pt", 4000)
for arm in sys.argv[2:]:
    src = f"{H}/ckpts/{env}/{arm}_fd2/seed42"; m = torch.load(f"{src}/{arm}_fd2_object.ckpt", map_location="cpu", weights_only=False).eval(); j = m.get_level(2); assert not getattr(j, "factored", False)
    for p in m.parameters(): p.requires_grad_(False)
    d_max = int(j.seg_d_max); dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
    def prep(emb, act):
        with torch.no_grad():
            h, c, lat = segment_states_and_actions(j, emb, act, torch.full((emb.shape[0], 3), 2, dtype=torch.long), d_max); h0, hg, a = h[:, 0].float(), h[:, 1].float(), lat[:, 0].float()
            eps = torch.cat([j.predict(h0[i:i + 2048, None], j.action_embed(a[i:i + 2048, None]).float() + dur_emb)[:, 0] for i in range(0, len(a), 2048)])
        return h0, hg, a, eps
    h0, hg, a, eps = prep(*tr); vh0, vhg, va_, veps = prep(*va)
    j.configure_factored(int(a.shape[1]), int(h0.shape[1]), 0.0); j.factored_mode = "noskip"
    for p in j.delta_net.parameters(): p.requires_grad_(True)
    opt = torch.optim.Adam(j.delta_net.parameters(), lr=1e-3); two = lambda n: torch.full((n, 1), 2.0); tgt = hg - eps
    for it in range(4000):
        idx = torch.randint(0, len(a), (1024,)); loss = ((j.action_effect(a[idx][:, None], two(1024))[:, 0] - tgt[idx]) ** 2).sum(-1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    for p in j.delta_net.parameters(): p.requires_grad_(False)
    with torch.no_grad():
        dv = j.action_effect(va_[:, None], two(len(va_)))[:, 0]; base = ((vhg - vh0) ** 2).sum(-1); e_plain = (((veps - vhg) ** 2).sum(-1) / base).mean(); e_graft = (((veps + dv - vhg) ** 2).sum(-1) / base).mean()
    lo, hi = a.quantile(0.01, 0), a.quantile(0.99, 0); rangev = (hi - lo).clamp_min(1e-6)
    def step(h, x, graft): 
        e = j.predict(h[:, None], j.action_embed(x[:, None]).float() + dur_emb)[:, 0]; return e + j.action_effect(x[:, None], two(len(x)))[:, 0] if graft else e
    def sv(graft): return np.array([torch.linalg.svdvals(torch.autograd.functional.jacobian(lambda x: step(vh0[s][None], x[None], graft)[0], va_[s]) * rangev[None]).numpy() for s in range(48)]).mean(0)
    r = {"env": env, "fit_rel_plain": float(e_plain), "fit_rel_graft": float(e_graft), "delta_norm_share": float((dv.norm(dim=-1) ** 2 / ((veps - vh0).norm(dim=-1) ** 2)).mean()), "jac_plain": [float(x) for x in sv(False)], "jac_graft": [float(x) for x in sv(True)]}
    new = f"{arm}_graft_fd2"; dst = f"{H}/ckpts/{env}/{new}/seed42"; os.makedirs(dst, exist_ok=True); torch.save(m, f"{dst}/{new}_object.ckpt")
    for f in ("config.yaml", "normalizer.pt", "DONE"):
        if os.path.exists(f"{src}/{f}"): shutil.copy(f"{src}/{f}", f"{dst}/{f}")
    out = f"{H}/results/diag/graft.json"; rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{arm}"] = r; json.dump(rep, open(out, "w"), indent=1); print(f"{env}/{arm}", json.dumps(r), flush=True)
print("saved")
