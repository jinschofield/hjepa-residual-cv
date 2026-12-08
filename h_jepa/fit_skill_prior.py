"""Nov 29: skill prior p(z | state) for a segmented level-2 model.  z is the 4-number top-level action of a real length-2 segment; the prior is a
diagonal Gaussian whose mean and spread are an MLP of the state the segment starts from, fitted by maximum likelihood on the TRAINING cache.
Saves ckpts/ENV/<arm>/seed42/skill_prior.pt in the format JEPA.rollout loads (SKILLPRIOR).  Also reports how much the state tells about the action.
usage: fit_skill_prior.py ENV ARM [ARM ...]"""
import os, sys, math, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; torch.manual_seed(0)
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_train.pt', 'pusht': 'pusht_l1_train.pt', 'cube': 'cube_l1_train.pt', 'fourroom': 'fourroom_l1_train.pt'}[env] }", "cpu")
tab = BoundaryTable.random_lengths({e: vc.T2[e] for e in vc.eps}, {2: 1.0}, 123); starts, _ = table_items(tab, vc, 3 * 2 + 2)
pick = torch.as_tensor(np.random.default_rng(0).choice(starts.numel(), min(60000, starts.numel()), replace=False))
for arm in sys.argv[2:]:
    o = f"{H}/ckpts/{env}/{arm}/seed42/skill_prior.pt"
    j = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).eval().get_level(2); d_max = int(j.seg_d_max); hs, as_ = [], []
    with torch.no_grad():
        for i in range(0, len(pick), 4096):
            e2, a2 = vc.span(starts[pick[i:i + 4096]], 3 * 2 + 2); h, _, lat = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], 3), 2, dtype=torch.long), d_max)
            hs.append(h[:, :3].reshape(-1, h.shape[-1]).float()); as_.append(lat.reshape(-1, lat.shape[-1]).float())
    h0, a = torch.cat(hs), torch.cat(as_); n = len(h0); perm = torch.randperm(n); h0, a = h0[perm], a[perm]; ntr = int(0.85 * n)
    mu_h, sd_h = h0[:ntr].mean(0), h0[:ntr].std(0) + 1e-6; mu_a, sd_a = a[:ntr].mean(0), a[:ntr].std(0) + 1e-6; X = (h0 - mu_h) / sd_h; Y = (a - mu_a) / sd_a; L = Y.shape[-1]
    g = torch.nn.Sequential(torch.nn.Linear(X.shape[-1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 2 * L)); opt = torch.optim.Adam(g.parameters(), 1e-3, weight_decay=1e-4)
    def nll(x, y):
        m, ls = g(x).chunk(2, -1); ls = ls.clamp(-4.0, 2.0); return (0.5 * ((y - m) / ls.exp()) ** 2 + ls).sum(-1).mean() + 0.5 * L * math.log(2 * math.pi)
    for it in range(4000):
        idx = torch.randint(0, ntr, (512,)); loss = nll(X[idx], Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        te = float(nll(X[ntr:], Y[ntr:])); unc = float((0.5 * Y[ntr:] ** 2).sum(-1).mean() + 0.5 * L * math.log(2 * math.pi)); m, ls = g(X[ntr:]).chunk(2, -1); z2 = (((Y[ntr:] - m) / ls.clamp(-4.0, 2.0).exp()) ** 2).mean(-1)
        r2 = 1 - ((Y[ntr:] - m) ** 2).mean(0) / Y[ntr:].var(0)
    torch.save({"g": g.state_dict(), "in": X.shape[-1], "out": L, "mu_h": mu_h, "sd_h": sd_h, "mu_a": mu_a, "sd_a": sd_a, "heldout_nll": te, "uncond_nll": unc, "n": n}, o)
    print(f"{env}/{arm}: n {n} | held-out nll: prior {te:.3f}, no state {unc:.3f}, gain {unc - te:.3f} nats | state explains action dims R2 {[round(float(x), 2) for x in r2]} | real actions: mean z2 {float(z2.mean()):.2f}, share over tolerance 1.0 {float((z2 > 1).float().mean()):.2f}, 95th pct {float(z2.quantile(0.95)):.2f} -> {o}", flush=True)
