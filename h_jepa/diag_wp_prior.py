"""Dec 2: does a charge on the planner's actions lower W?  W = how far the waypoints of the planner's own 4-action search sit from the real states, in real
moves, when the search aims at the real state 4 segments ahead (held-out windows).  The search is run with no charge, with the bound on action size, and
with the state prior, at several weights relative to the goal cost (which is the squared distance left over the squared start distance).
Also reported: how much of the way the plan leaves, and how far the chosen actions are from the real ones.  usage: diag_wp_prior.py ENV ARM"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, arm = sys.argv[1], sys.argv[2]; torch.manual_seed(0); NSEG = 4; N = int(os.environ.get("WP_N", 128)); S = 16; TOL = float(os.environ.get("TOL", 3.0))
vc = Cache(f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_train.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }", "cpu")
rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[:3000]; nt = max(8, len(eps) // 3)
def items(ep_list, per_ep, cap):
    out = []
    for e in ep_list:
        ks = np.arange(0, vc.T2[e] - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(per_ep, len(ks)), replace=False): out.append((e, int(k)))
    rng.shuffle(out); return out[:cap]
it_t = items(eps[:nt], max(1, int(np.ceil(N / nt))), N); it_p = items(eps[nt:], 2, 4096); st = lambda it: torch.as_tensor([vc.off[e] + k for e, k in it], dtype=torch.long)
m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
for p in m.parameters(): p.requires_grad_(False)
dur = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
def step(h, a):
    e_ = j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur)[:, 0]
    return e_ if not fact else j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), e_[:, None])[:, 0]
def encode(s_):
    e2, a2 = vc.span(s_, 2 * NSEG + 2)
    with torch.no_grad(): h, _, lat = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max)
    return h.float(), lat.float()
hT, aT = encode(st(it_t)); _, aP = encode(st(it_p)); n = hT.shape[0]; ix = torch.arange(n); h0 = hT[:, 0]; codes = aP.reshape(-1, aP.shape[-1]); lo, hi = codes.quantile(0.02, 0), codes.quantile(0.98, 0)
d = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/skill_prior.pt", map_location="cpu", weights_only=False)
g = torch.nn.Sequential(torch.nn.Linear(d["in"], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 2 * d["out"])); g.load_state_dict(d["g"]); [q.requires_grad_(False) for q in g.parameters()]
def charge(h, a, kind):
    z = (a - d["mu_a"]) / d["sd_a"]
    if kind == "bound": e_ = (z ** 2).mean(-1)
    else: mm, ls = g(((h - d["mu_h"]) / d["sd_h"]).detach()).chunk(2, -1); e_ = (((z - mm) / ls.clamp(-4.0, 2.0).exp()) ** 2).mean(-1)
    return torch.relu(e_ - TOL)
def run(kind, w):
    gT = hT[:, NSEG]; d0 = ((h0 - gT) ** 2).sum(-1); d0 = torch.maximum(d0, 0.25 * d0.median()); gen = torch.Generator().manual_seed(0)
    A = (lo + (hi - lo) * torch.rand(n * S, NSEG, codes.shape[1], generator=gen)).requires_grad_(True); opt = torch.optim.AdamW([A], lr=0.1); gg = gT.repeat_interleave(S, 0); dd = d0.repeat_interleave(S, 0)
    def roll(A_):
        cur = h0.repeat_interleave(A_.shape[0] // n, 0); hs, ch = [], 0.0
        for k in range(NSEG):
            if kind: ch = ch + charge(cur, A_[:, k], kind)
            cur = step(cur, A_[:, k]); hs.append(cur)
        return torch.stack(hs, 1), ch
    for _ in range(90):
        Wr, ch = roll(A); c = ((Wr[:, -1] - gg) ** 2).sum(-1) / dd + (w * ch if kind else 0.0); opt.zero_grad(); c.sum().backward(); opt.step()
        with torch.no_grad(): A.copy_(torch.minimum(torch.maximum(A, lo), hi))
    with torch.no_grad():
        Wr, ch = roll(A); goal = ((Wr[:, -1] - gg) ** 2).sum(-1) / dd; tot = (goal + (w * ch if kind else 0.0)).view(n, S); b = tot.argmin(1); Wb = Wr.view(n, S, NSEG, -1)[ix, b]; Ab = A.view(n, S, NSEG, -1)[ix, b]
        mv = (hT[:, 1:] - hT[:, :-1]).norm(dim=-1); mv = torch.maximum(mv, 0.5 * mv.median()); off = ((Wb[:, : NSEG - 1] - hT[:, 1:NSEG]).norm(dim=-1) / mv[:, : NSEG - 1]).mean(1)
        z = ((Ab - d["mu_a"]) / d["sd_a"]); zr = ((aT - d["mu_a"]) / d["sd_a"])
        return {"W": float(off.median()), "left": float(goal.view(n, S)[ix, b].sqrt().median()), "act_from_real": float(((Ab - aT) / d["sd_a"]).pow(2).mean(-1).sqrt().median()), "act_size": float(z.pow(2).mean(-1).sqrt().median()), "real_act_size": float(zr.pow(2).mean(-1).sqrt().median())}
out = f"{H}/results/diag/wp_prior_{env}.json"; rep = json.load(open(out)) if os.path.exists(out) else {}; rep.setdefault(arm, {})
with torch.no_grad():
    wr = torch.stack([step(hT[:, k], aT[:, k]) for k in range(NSEG)], 1)
for kind, ws in [(None, [0]), ("bound", [0.01, 0.1, 1.0]), ("state", [0.01, 0.1, 1.0])]:
    for w in ws:
        r = run(kind, w); rep[arm][f"{kind or 'none'}_{w}"] = r
        print(f"{env} {arm} | {('no charge' if not kind else kind + ' prior' if kind == 'state' else 'bound'):12s} weight {w:<5} | W {r['W']:.3f} | plan leaves {100 * r['left']:5.1f}% | chosen actions: size {r['act_size']:.2f} (real {r['real_act_size']:.2f}), distance from the real actions {r['act_from_real']:.2f}", flush=True)
json.dump(rep, open(out, "w"), indent=1)
