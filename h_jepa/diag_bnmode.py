"""Dec 1: does the top level see different states in training mode and in evaluation mode?  The in-training search reaches its target (4% left) when the
true states are encoded in training mode, and not (40% left) when they are encoded in evaluation mode, which is how the planner always sees them.
For training windows of 3 segments of length 2: the gap between the two encodings, the one-step error of the predictor on each, the short search on each,
and the same after re-estimating the normalisation statistics on training data (evaluation mode with recalibrated statistics).
usage: diag_bnmode.py ENV ARM"""
import os, sys, copy, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items, segment_states_and_actions
from segmentation import BoundaryTable
H = os.environ["HJEPA_HOME"]; env, arm = sys.argv[1], sys.argv[2]; torch.manual_seed(0); K = 3; S = 4
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_train.pt', 'pusht': 'pusht_l1_train.pt', 'cube': 'cube_l1_train.pt', 'fourroom': 'fourroom_l1_train.pt'}[env] }", "cpu")
starts, _ = table_items(BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2), vc, 1 + 3 * 2); g = torch.Generator().manual_seed(0)
m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False); j = m.get_level(2); d_max = int(j.seg_d_max)
for p in m.parameters(): p.requires_grad_(False)
kinds = {}
for n_, mod in j.named_modules():
    t = type(mod).__name__
    if "Norm" in t or "Dropout" in t: kinds.setdefault(t, []).append(n_ + (f"(p={mod.p})" if "Dropout" in t else ""))
print(env, arm, "| modules that differ between modes:", {k: (len(v), v[:4]) for k, v in kinds.items()}, flush=True)
seg = lambda n: torch.full((n, K), 2, dtype=torch.long)
def enc(sel, train):
    e2, a2 = vc.span(starts[sel], 7); j.train(train)
    with torch.no_grad(): h, c, lat = segment_states_and_actions(j, e2, a2, seg(len(sel)), d_max)
    j.eval(); return h.float(), lat.float()
def step(h, a):
    c = j.action_embed(a[:, None]).float() + j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float(); e_ = j.predict(h[:, None], c)[:, 0]
    return e_ if not getattr(j, "factored", False) else j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), e_[:, None])[:, 0]
def report(tag, h, lat):
    n = h.shape[0]
    with torch.no_grad(): pr = torch.stack([step(h[:, k], lat[:, k]) for k in range(K)], 1)
    mv = (h[:, 1:] - h[:, :-1]).norm(dim=-1); one = ((pr - h[:, 1:]).norm(dim=-1) / mv.clamp_min(0.5 * mv.median())).median()
    nn = min(n, 32); hh, uu = h[:nn], lat.reshape(-1, lat.shape[-1]); lo, hi = uu.quantile(0.02, 0), uu.quantile(0.98, 0)
    d0 = ((hh[:, 0] - hh[:, K]) ** 2).sum(-1); d0 = torch.maximum(d0, 0.25 * d0.median()); gS, dS = hh[:, K].repeat_interleave(S, 0), d0.repeat_interleave(S, 0)
    def roll(A):
        cur = hh[:, 0].repeat_interleave(A.shape[0] // nn, 0); o = []
        for k in range(K): cur = step(cur, A[:, k]); o.append(cur)
        return torch.stack(o, 1)
    out = {}
    for steps in (9, 90):
        gen = torch.Generator().manual_seed(1); A = (lo + (hi - lo) * torch.rand(nn * S, K, uu.shape[-1], generator=gen)).requires_grad_(True); opt = torch.optim.AdamW([A], lr=0.1)
        with torch.enable_grad():
            for _ in range(steps):
                cc = (((roll(A)[:, -1] - gS) ** 2).sum(-1) / dS).sum(); (gA,) = torch.autograd.grad(cc, A); A.grad = gA; opt.step()
                with torch.no_grad(): A.copy_(torch.minimum(torch.maximum(A, lo), hi))
        with torch.no_grad():
            W = roll(A); c = (((W[:, -1] - gS) ** 2).sum(-1) / dS).view(nn, S); b = c.argmin(1); Wb = W.view(nn, S, K, -1)[torch.arange(nn), b]
            off = ((Wb[:, : K - 1] - hh[:, 1:K]).norm(dim=-1) / mv[:nn, : K - 1].clamp_min(0.5 * mv.median())).mean()
        out[steps] = (float(c.min(1).values.sqrt().mean()), float(off))
    print(f"   {tag:44s} one-step error / real move {float(one):.3f} | state std per dim: mean {float(h.reshape(-1, h.shape[-1]).std(0).mean()):.3f} | search 9 steps: left {out[9][0]:.3f}, waypoints off {out[9][1]:.3f} | search 90 steps: left {out[90][0]:.3f}, waypoints off {out[90][1]:.3f}", flush=True)
sel = torch.randint(len(starts), (128,), generator=g); sel16 = sel[:16]
h_tr, l_tr = enc(sel, True); h_ev, l_ev = enc(sel, False); h_tr16, l_tr16 = enc(sel16, True)
mv = (h_ev[:, 1:] - h_ev[:, :-1]).norm(dim=-1).median()
print(f"   gap between the two encodings of the same states, over a real move: {float((h_tr - h_ev).norm(dim=-1).median() / mv):.3f} | actions: {float((l_tr - l_ev).norm(dim=-1).median() / l_ev.reshape(-1, l_ev.shape[-1]).std(0).norm()):.3f} | same states in a batch of 16 instead of 128, training mode: {float((h_tr16 - h_tr[:16]).norm(dim=-1).median() / mv):.3f}", flush=True)
report("training mode, batch of 128 windows", h_tr, l_tr); report("training mode, batch of 16 windows", h_tr16, l_tr16); report("evaluation mode (what the planner sees)", h_ev, l_ev)
j2 = copy.deepcopy(j); bns = [mod for mod in j2.modules() if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm)]
if bns:
    for b_ in bns: b_.reset_running_stats(); b_.momentum = None
    j2.train()
    for mod in j2.modules():
        if "Dropout" in type(mod).__name__: mod.eval()
    with torch.no_grad():
        for i in range(200):
            e2, a2 = vc.span(starts[torch.randint(len(starts), (128,), generator=g)], 7); segment_states_and_actions(j2, e2, a2, seg(128), d_max)
    j2.eval(); j = j2; h_rc, l_rc = enc(sel, False)
    print(f"   after re-estimating the statistics on 25,600 training windows: gap to training mode {float((h_tr - h_rc).norm(dim=-1).median() / mv):.3f} (was {float((h_tr - h_ev).norm(dim=-1).median() / mv):.3f})", flush=True)
    report("evaluation mode, statistics re-estimated", h_rc, l_rc)
