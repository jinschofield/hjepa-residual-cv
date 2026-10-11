"""Cross-entropy-method solver: the GradientSolver's plumbing with a gradient-free inner loop."""

import time

import numpy as np
import torch

from .gd import GradientSolver


class CEMSolver(GradientSolver):
    """Sample a population around a diagonal Gaussian, refit it to the elites, repeat; keep the best candidate seen.

    Args (on top of GradientSolver's): elite_frac, momentum (new = momentum * old + (1 - momentum) * elite statistic).
    `n_steps` is the number of CEM rounds; `num_samples` the population; the initial Gaussian is the prior (mean, var_scale * std)
    exactly as the GD solver's initial population; clip bounds apply to every sample."""

    def __init__(self, *args, elite_frac: float = 0.1, momentum: float = 0.5, project_to_queue: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.elite_frac, self.momentum, self.project_to_queue = float(elite_frac), float(momentum), bool(project_to_queue)

    def _project(self, x: torch.Tensor) -> torch.Tensor:
        """Replace every sampled action vector by its nearest queued (training) latent action: keeps the population on the manifold
        the predictor was trained on instead of merely inside its per-dimension box."""
        queue = getattr(self.model, "get_latent_action_queue", lambda: None)()
        if not (torch.is_tensor(queue) and queue.numel() > 0): return x
        q = queue.detach().to(x.device, x.dtype); flat = x.reshape(-1, x.shape[-1]); out = torch.empty_like(flat)
        for i in range(0, flat.shape[0], 8192):
            out[i:i + 8192] = q[torch.cdist(flat[i:i + 8192], q).argmin(1)]
        return out.view_as(x)

    def solve(self, info_dict: dict, init_action: torch.Tensor | None = None, planning_horizon: int | None = None, steps_taken: int | None = None, eval_budget: int | None = None) -> dict:
        from .solver import get_planning_horizon
        if planning_horizon is None:
            planning_horizon = get_planning_horizon(configured_horizon=self.horizon, replanning_interval=int(self._config.receding_horizon) * int(self._config.action_block), steps_taken=steps_taken, eval_budget=eval_budget)
        with torch.no_grad():
            self.init_action(init_action, planning_horizon=int(planning_horizon))
        outputs = {}; cost_last_n = max(1, int(self._config.cost_last_n)); iw = float(self._config.intermediate_cost_weight)
        clip_bounds = self._get_action_clip_bounds(); batch_size = self.batch_size if self.batch_size is not None else self.n_envs
        tops, iters, times = [], [], []; k = max(2, int(round(self.elite_frac * self.num_samples)))
        for start_idx in range(0, self.n_envs, batch_size):
            end_idx = min(start_idx + batch_size, self.n_envs); bs = end_idx - start_idx; t0 = time.time()
            x = self.init[start_idx:end_idx].clone().detach()                                 # (bs, S, T, A)
            mean = x.mean(1, keepdim=True); std = x.std(1, keepdim=True).clamp(min=1e-3)
            infos = self._expand_info_dict_for_samples(info_dict, start_idx, end_idx, num_samples=self.num_samples)
            best_cost = torch.full((bs,), float("inf"), device=x.device); best_x = x[:, 0].clone(); best_score = float("inf"); stalled = 0
            with torch.no_grad():
                for step in range(self.n_steps):
                    cur = infos.copy(); cur["cost_last_n"] = cost_last_n; cur["intermediate_cost_weight"] = iw
                    costs = self.model.get_cost(cur, x)                                           # (bs, S)
                    for key in ("embed_0", "goal_embed_0"): infos.setdefault(key, cur[key])
                    cm, ci = costs.min(dim=1); imp = cm < best_cost
                    best_x[imp] = x[torch.arange(bs, device=x.device), ci][imp]; best_cost = torch.minimum(best_cost, cm)
                    idx = costs.topk(k, dim=1, largest=False).indices
                    elites = torch.gather(x, 1, idx[:, :, None, None].expand(bs, k, *x.shape[2:]))
                    mean = self.momentum * mean + (1 - self.momentum) * elites.mean(1, keepdim=True)
                    std = self.momentum * std + (1 - self.momentum) * elites.std(1, keepdim=True).clamp(min=1e-3)
                    x = mean + std * torch.randn(x.shape, generator=self.torch_gen, device=x.device); x[:, :k] = elites
                    if clip_bounds is not None:
                        lo, hi = clip_bounds; x = x.clamp(min=lo.view(1, 1, 1, -1), max=hi.view(1, 1, 1, -1))
                    if self.project_to_queue: x = self._project(x)
                    score = float(best_cost.mean())
                    if self._has_significant_improvement(score, best_score, self.early_stop_rel_delta): best_score, stalled = score, 0
                    else:
                        stalled += 1
                        if step + 1 >= self.min_its and self.early_stop_patience > 0 and stalled >= self.early_stop_patience: break
            with torch.no_grad(): self.init[start_idx:end_idx] = x
            tops.append(best_x.detach().cpu()); iters.extend([step + 1] * bs); times.extend([time.time() - t0] * bs)
        outputs["actions"] = torch.cat(tops, dim=0)
        outputs["predictions"] = self._rollout_final_actions(info_dict, outputs["actions"])
        self.solve_records.append(dict(level=int(getattr(self, "level", 1)), planning_horizon=int(planning_horizon), num_samples=int(self.num_samples), n_iters=[int(i) for i in iters], wall_clock=[float(t) for t in times], method="cem"))
        return outputs
