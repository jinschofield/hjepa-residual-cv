"""GRASP baseline for one level of the hierarchical planner (Dec 22).

Psenka, Rabbat, Krishnapriyan, LeCun, Bar: "Parallel Stochastic Gradient-Based Planning for World Models", arXiv 2602.00475.
The logic follows the authors' solver for JEPA world models in the stable-worldmodel library (github.com/michael-psenka/le-wm-grasp,
grasp_solver.py) and uses its released settings (config/eval/solver/grasp.yaml), except the step budget.  Notes, sources and every
difference from the paper: /scratch/js16012/tmp/bl22/grasp/NOTES.md.

Opt-in through the environment (hook in hierarchical_solver.py): GRASP=1 replaces the gradient planner of level GRASP_LEVEL (default 2).
With GRASP unset nothing here is imported.

For every candidate plan (the plain planner's own start, box, goal cost and selection rule are kept):

    virtual states   s_t = s_0 + (t/T)(g - s_0),  t = 1..T-1          (s_0 the current state, s_T = g the goal, both fixed)
    lifted step      pred_t = F(sg(s_t), a_t)  for all t in one call   (sg = stop-gradient: no gradient through the state input)
                     L = sum_t mean_D (pred_t - s_{t+1})^2 + gamma * sum_t mean_D (pred_t - g)^2
                     one Adam step on (s, a) with rates (GRASP_LR_S, GRASP_LR_A); clamp a to the box; s_t += GRASP_SIGMA * N(0, I)
    sync             after lifted step k when (k + 1) % GRASP_SYNC_EVERY == 0: GRASP_SYNC_STEPS steps of a new Adam (GRASP_SYNC_LR)
                     on the actions only, on the plain goal cost of the full rollout from s_0; clamp to the box after every step
    result           after GRASP_STEPS lifted steps, the candidate with the lowest plain goal cost of its full rollout

F is the level's own one-step rollout (the same function the plain planner calls).
"""

import os
import time

import torch


def settings() -> dict:
    e = os.environ.get
    return dict(
        steps=int(e("GRASP_STEPS", 150)),            # lifted steps per planning call (the authors' adapter: 750; see NOTES.md for the cut)
        sync_every=int(e("GRASP_SYNC_EVERY", 50)),   # authors' adapter: gd_interval 50   (paper, DINO-WM: 100)
        sync_steps=int(e("GRASP_SYNC_STEPS", 10)),   # authors' adapter: gd_opt_steps 10  (paper, DINO-WM: 25)
        lr_s=float(e("GRASP_LR_S", 0.1)),            # Adam rate of the virtual states
        lr_a=float(e("GRASP_LR_A", 0.005)),          # Adam rate of the actions in the lifted steps
        sync_lr=float(e("GRASP_SYNC_LR", 0.05)),     # Adam rate of the actions in the sync steps
        sigma=float(e("GRASP_SIGMA", 0.005)),        # state noise per lifted step (paper, DINO-WM features: 0.5)
        gamma=float(e("GRASP_GAMMA", 1.0)),          # weight of the dense goal term
        log_first=int(e("GRASP_LOG_FIRST", 3)),      # print diagnostics for the first calls, then every GRASP_LOG_EVERY-th
        log_every=int(e("GRASP_LOG_EVERY", 200)),
    )


_STATE = {"said": False, "calls": 0}


def one_step(cost_model, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """F(s, a) for N independent pairs: states (N, D), actions (N, A) -> next states (N, D).

    One call of the level's own rollout with N pseudo-environments, one candidate each and one planned action, so the action
    embedding, the segment-length conditioning and the predictor are exactly those of the plain planner's rollout."""
    N, D = states.shape
    info = {"pixels": states.new_zeros(N, 1, 1), "embed_0": states.reshape(N, 1, 1, D)}
    pred = cost_model.rollout(info, actions.reshape(N, 1, 1, actions.shape[-1]))["predicted_embed_0"]
    assert pred.shape == (N, 1, 2, D), f"GRASP one_step: unexpected rollout shape {tuple(pred.shape)} for N={N}, D={D}"
    return pred[:, 0, 1]


def solve(solver, info_dict: dict, planning_horizon=None, steps_taken=None, eval_budget=None) -> dict:
    """Drop-in for GradientSolver.solve at one level: same inputs, same output dictionary."""
    cfg = settings()
    t_start = time.time()
    cm = solver.model                                   # LevelCostModel of this level
    jepa = cm.model
    level = int(getattr(solver, "level", getattr(cm, "level", -1)))
    if getattr(jepa, "explicit_mode", None) is not None:
        raise RuntimeError("GRASP: written for the plain level model (no explicit lower actions)")
    if bool(info_dict.get("goal_embed_0_in_upper_space", False)):
        raise RuntimeError("GRASP: the goal must be a latent of the planned level (top level only)")

    cost_last_n = max(1, int(solver._config.cost_last_n))
    icw = float(solver._config.intermediate_cost_weight)
    if planning_horizon is None:
        import stable_worldmodel.solver.gd as _gd
        planning_horizon = _gd.get_planning_horizon(
            configured_horizon=solver.horizon,
            replanning_interval=int(solver._config.receding_horizon) * int(solver._config.action_block),
            steps_taken=steps_taken,
            eval_budget=eval_budget,
        )

    with torch.no_grad():
        solver.init_action(None, planning_horizon=planning_horizon)      # the plain planner's start: candidate 0 at the stored mean, the rest with the prior noise
    clip = solver._get_action_clip_bounds()                              # the 2-98% box of the stored latent actions
    S = int(solver.num_samples)
    K, every, J = cfg["steps"], cfg["sync_every"], cfg["sync_steps"]
    call = _STATE["calls"]; _STATE["calls"] += 1
    log = call < cfg["log_first"] or (cfg["log_every"] > 0 and call % cfg["log_every"] == 0)

    if not _STATE["said"]:
        _STATE["said"] = True
        box = "none" if clip is None else f"lower {[round(float(x), 3) for x in clip[0]]} upper {[round(float(x), 3) for x in clip[1]]}"
        prior = solver._get_action_prior_stats()
        pr = "none" if prior is None else f"mean {[round(float(x), 3) for x in prior[0]]} std {[round(float(x), 3) for x in prior[1]]}"
        print(f"GRASP active: level {level} | lifted steps {K}, sync every {every} with {J} Adam steps at rate {cfg['sync_lr']} | Adam rates: states {cfg['lr_s']}, "
              f"actions {cfg['lr_a']} | state noise {cfg['sigma']} | gamma {cfg['gamma']} | candidates {S} | box {box} | stored actions {pr}", flush=True)

    batch_size = solver.batch_size if solver.batch_size is not None else solver.n_envs
    top_actions, best_costs, per_env_time = [], [], []
    for start in range(0, solver.n_envs, batch_size):
        end = min(start + batch_size, solver.n_envs)
        bs = end - start
        t0 = time.time()
        infos = solver._expand_info_dict_for_samples(info_dict, start, end, num_samples=S)
        e0, gl = infos["embed_0"], infos["goal_embed_0"]
        if not (e0.ndim == 4 and gl.ndim == 4 and e0.shape[2] == 1 and gl.shape[2] == 1 and e0.shape[-1] == gl.shape[-1]):
            raise RuntimeError(f"GRASP: expected one context state and one goal state per env, got embed_0 {tuple(e0.shape)}, goal_embed_0 {tuple(gl.shape)}")
        if infos["pixels"].size(2) != 1:
            raise RuntimeError(f"GRASP: written for history 1, got {infos['pixels'].size(2)}")
        s0 = e0[:, 0, -1].detach()                                       # (bs, D)
        g = gl[:, 0, -1].detach()                                        # (bs, D)
        D = s0.shape[-1]

        a = solver.init[start:end].clone().detach().requires_grad_(True)   # (bs, S, T, A)
        T, A = a.shape[2], a.shape[3]
        nv = T - 1
        s0x = s0[:, None, None, :].expand(bs, S, 1, D)
        gx = g[:, None, None, :].expand(bs, S, 1, D)
        tt = torch.linspace(0, 1, nv + 2, device=s0.device, dtype=s0.dtype)[1:-1].view(1, 1, nv, 1)
        sv = (s0x + tt * (gx - s0x)).clone().requires_grad_(True)        # (bs, S, T-1, D) virtual states on the line from s_0 to g
        denom = float(D * min(cost_last_n, T))                           # the plain goal cost sums over these entries; the authors use the mean

        def clamp_(x):
            if clip is not None:
                x.data.clamp_(min=clip[0].view(1, 1, 1, -1), max=clip[1].view(1, 1, 1, -1))

        def plain_cost(x):
            ci = infos.copy(); ci["cost_last_n"] = cost_last_n; ci["intermediate_cost_weight"] = icw
            return cm.get_cost(ci, x)                                    # (bs, S): the plain planner's cost of the full rollout from s_0

        def new_opt():
            return torch.optim.Adam([{"params": [sv], "lr": cfg["lr_s"]}, {"params": [a], "lr": cfg["lr_a"]}])

        notes = []
        if log:
            with torch.no_grad():
                c0 = plain_cost(a)
                both = torch.cat([s0, g], 0)
                notes.append(f"latent std over entries {float(both.std()):.3f}, start-goal mse {float(((g - s0) ** 2).mean()):.4f}")
                notes.append(f"cost of the start actions: best {float(c0.min(1).values.mean()):.4f} mean {float(c0.mean()):.4f}")

        with torch.enable_grad():
            opt = new_opt()
            n_sync = 0
            for k in range(K):
                s_full = torch.cat([s0x, sv, gx], dim=2)                 # (bs, S, T+1, D)
                pred = one_step(cm, s_full[:, :, :T].detach().reshape(-1, D), a.reshape(-1, A)).view(bs, S, T, D)
                l_dyn = ((pred - s_full[:, :, 1:]) ** 2).mean(-1).sum(-1)    # (bs, S)
                l_goal = ((pred - gx) ** 2).mean(-1).sum(-1)                 # (bs, S)
                loss = (l_dyn + cfg["gamma"] * l_goal).sum()                 # candidates are independent problems
                g_s, g_a = torch.autograd.grad(loss, [sv, a], allow_unused=True)
                sv.grad, a.grad = g_s, g_a
                opt.step(); opt.zero_grad(set_to_none=True)
                clamp_(a)
                if cfg["sigma"] > 0 and nv > 0:
                    sv.data.add_(cfg["sigma"] * torch.randn(sv.shape, generator=solver.torch_gen, device=sv.device, dtype=sv.dtype))
                if log and (k == 0 or (k + 1) % max(every, 1) == 0 or k == K - 1):
                    notes.append(f"lifted step {k}: dynamics {float(l_dyn.mean()):.4f} goal {float(l_goal.mean()):.4f}")

                if every > 0 and (k + 1) % every == 0 and k > 0:         # periodic sync on the full rollout, actions only
                    a_sync = a.detach().clone().requires_grad_(True)
                    sopt = torch.optim.Adam([a_sync], lr=cfg["sync_lr"])
                    c_first = None
                    for _ in range(J):
                        costs = plain_cost(a_sync)
                        if c_first is None: c_first = costs.detach()
                        (g_a,) = torch.autograd.grad(costs.sum() / denom, [a_sync])
                        a_sync.grad = g_a
                        sopt.step(); sopt.zero_grad(set_to_none=True)
                        clamp_(a_sync)
                    a.data.copy_(a_sync.data)
                    n_sync += 1
                    opt = new_opt()                                      # as in the authors' solver: the optimizer is rebuilt, the states are kept
                    if log:
                        with torch.no_grad(): c_last = plain_cost(a)
                        notes.append(f"sync {n_sync}: mean cost {float(c_first.mean()):.4f} -> {float(c_last.mean()):.4f}, best {float(c_first.min(1).values.mean()):.4f} -> {float(c_last.min(1).values.mean()):.4f}")

        with torch.no_grad():
            final_costs = plain_cost(a)
            if not bool(torch.isfinite(final_costs).all()):
                raise RuntimeError("GRASP: non-finite final cost")
            top_idx = torch.argsort(final_costs, dim=1)[:, 0]
            bi = torch.arange(bs, device=a.device)
            top_actions.append(a[bi, top_idx].detach().cpu())
            best_costs.append(final_costs[bi, top_idx].detach().cpu())
            solver.init[start:end] = a
        per_env_time.extend([time.time() - t0] * bs)
        if log and start == 0:
            print(f"GRASP call {call} (level {level}, T={T}, S={S}, D={D}, A={A}, envs {solver.n_envs}): " + " | ".join(notes)
                  + f" | final best cost {float(best_costs[-1].mean()):.4f} (candidate {int(top_idx[0])}) | syncs {n_sync} | {time.time() - t0:.2f} s", flush=True)

    outputs = {"actions": torch.cat(top_actions, dim=0), "best_cost": torch.cat(best_costs, dim=0)}
    outputs["predictions"] = solver._rollout_final_actions(info_dict, outputs["actions"])
    t_end = time.time()
    n_sync_total = (K // every if every > 0 else 0)
    solver.solve_records.append({
        "level": level,
        "horizon": int(planning_horizon),
        "num_samples": S,
        "n_iters": [int(K + n_sync_total * J)] * int(solver.n_envs),      # lifted steps plus sync steps, per env
        "wall_clock": t_end - t_start,
        "wall_clock_per_env": per_env_time,
        "grasp": {"lifted_steps": int(K), "sync_steps": int(n_sync_total * J)},
    })
    return outputs
