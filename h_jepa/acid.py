"""Dec 22: ACID baseline (Seo et al. 2026, arXiv 2607.02403, Algorithm 1) for the level-2 gradient planner.

Planning cost of one candidate:   c = c_g + w_a * c_a
  c_g  the goal cost that the planner already uses (distance of the last imagined state to the goal)
  c_a  = (1/H) * sum_t || a_t - G(zhat_t, zhat_{t+1}) ||^2      action consistency, in standardized action units
  w_a  = lambda * sigma_g / sigma_a                             sigma = standard deviation over the candidates of the current iteration, detached
G is an inverse model that fit_acid_idm.py trains on REAL consecutive top-level states (never on imagined ones).

Switches (all off by default, so the planner is unchanged without them):
  ACID_IDM     path of the inverse model (acid_idm.pt)
  ACID_LAMBDA  lambda of the adaptive weight (the paper's default is 0.07); 0 = off
  ACID_LEVEL   level whose cost gets the term (default 2)
Hooks: JEPA.rollout (models/jepa.py) stores the per-step residual as info["predicted_acid_0"]; get_cost (hierarchical_solver.py) calls augment()."""
import os
import torch


def make_mlp(n_in, n_out):
    return torch.nn.Sequential(torch.nn.Linear(n_in, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, n_out))


def features(h, nxt, st):
    """Input of the inverse model: the standardized state and the standardized state change."""
    return torch.cat([(h - st["mu_h"]) / st["sd_h"], (nxt - h - st["mu_d"]) / st["sd_d"]], -1)


def on():
    return bool(os.environ.get("ACID_IDM")) and float(os.environ.get("ACID_LAMBDA", 0)) != 0


def step_residual(model, emb, act):
    """emb (BS, T+1, D) imagined top-level states, act (BS, T, A) planned latent macro-actions -> (BS, T) residual per planned step."""
    if not hasattr(model, "_acid"):
        d = torch.load(os.environ["ACID_IDM"], map_location=emb.device, weights_only=False)
        g = make_mlp(d["in"], d["out"]).to(emb.device); g.load_state_dict(d["g"]); [q.requires_grad_(False) for q in g.parameters()]
        model._acid = (g.eval(), {k: d[k].to(emb.device) for k in ("mu_h", "sd_h", "mu_d", "sd_d", "mu_a", "sd_a")})
        print(f"ACID: loaded {os.environ['ACID_IDM']} | held-out error of the inverse model {d.get('heldout_err', float('nan')):.4f} | level {getattr(model, 'level', None)}", flush=True)
    g, st = model._acid
    h, nxt, a = emb[:, :-1].float(), emb[:, 1:].float(), act.float()
    return ((g(features(h, nxt, st)) - (a - st["mu_a"]) / st["sd_a"]) ** 2).mean(-1)


def augment(solver, cost, resid):
    """cost (B, S) goal cost of every candidate, resid (B, S, T) per-step residual -> cost + w_a * c_a with the adaptive weight."""
    lam = float(os.environ.get("ACID_LAMBDA", 0))
    c_a = resid.mean(-1).to(cost.dtype).reshape(cost.shape)
    if cost.shape[1] < 2:                                                                         # one candidate has no spread: the weight is undefined, the term is left out
        if not getattr(solver, "_acid_one", False): solver._acid_one = True; print(f"ACID: one candidate only (shape {tuple(cost.shape)}), term left out for this call", flush=True)
        return cost
    with torch.no_grad():
        s_g, s_a = cost.detach().float().std(1, keepdim=True), c_a.detach().float().std(1, keepdim=True)
        w = (lam * s_g / s_a.clamp_min(1e-12)).to(cost.dtype)
        w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
    n = getattr(solver, "_acid_calls", 0); solver._acid_calls = n + 1
    if n in (0, 1, 50):                                                                           # first calls and one late call of the first plan
        print(f"ACID: level {solver.level} call {n} lambda {lam} | candidates {cost.shape[1]} | sigma_g {float(s_g.mean()):.5f} sigma_a {float(s_a.mean()):.5f} weight w_a {float(w.mean()):.5f} | "
              f"goal cost mean {float(cost.mean()):.5f} | consistency cost mean {float(c_a.mean()):.5f}", flush=True)
    return cost + w * c_a
