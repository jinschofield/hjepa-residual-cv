"""RouterSolver (Oct 27, reverse-MDP test): a level-2 'solver' with no search.  A trained router (make_router.py) maps the current level-2
state and the goal's level-2 state to one of K pieces (k-means centroids of the macro-action latent); the piece's centroid is the macro-action,
repeated over the planning horizon (the hierarchical planner executes the first segment and re-plans).  Everything else (encoding, the
prediction rollout that gives level 1 its subgoals, configure) is inherited from GradientSolver."""
import time, torch, torch.nn as nn
from .gd import GradientSolver


class RouterSolver(GradientSolver):
    def __init__(self, *args, router_path: str, route_mode: str = "state_goal", **kwargs):
        super().__init__(*args, **kwargs)
        r = torch.load(router_path, map_location="cpu", weights_only=False)
        self.K, self.centroids, self.r_mu, self.r_sd = int(r["K"]), r["centroids"].float(), r["mu"].float(), r["sd"].float()
        self.router = nn.Sequential(nn.Linear(r["in_dim"], r["hidden"]), nn.GELU(), nn.Linear(r["hidden"], r["hidden"]), nn.GELU(), nn.Linear(r["hidden"], self.K))
        self.router.load_state_dict(r["state_dict"]); self.router.eval(); self.route_mode = route_mode; self.route_hist = {}

    @staticmethod
    def _last_state(t):
        t = t.detach().float()
        while t.ndim > 3: t = t[:, 0]
        return t[:, -1] if t.ndim == 3 else t

    @torch.no_grad()
    def solve(self, info_dict: dict, init_action=None, planning_horizon=None, steps_taken=None, eval_budget=None) -> dict:
        t0 = time.time()
        if planning_horizon is None: planning_horizon = self.horizon
        info = self._expand_info_dict_for_samples(info_dict, 0, self.n_envs, num_samples=1)
        info["cost_last_n"] = 1; info["intermediate_cost_weight"] = 0.0
        zero = torch.zeros(self.n_envs, 1, int(planning_horizon), self.action_dim, device=self.device)
        self.model.get_cost(info, zero)                                   # encodes the observation and the goal into info['embed_0'] / info['goal_embed_0']
        h, g = self._last_state(info["embed_0"]).to(self.device), self._last_state(info["goal_embed_0"]).to(self.device)
        if self.route_mode == "state": g = torch.zeros_like(g)
        x = torch.cat([h, g], 1).cpu(); logits = self.router((x - self.r_mu) / self.r_sd); piece = logits.argmax(1)
        for p in piece.tolist(): self.route_hist[p] = self.route_hist.get(p, 0) + 1
        self._n_solves = getattr(self, "_n_solves", 0) + 1
        if self._n_solves % 50 == 1: print(f"metrics router pieces after {self._n_solves} calls: {dict(sorted(self.route_hist.items()))}", flush=True)
        u = self.centroids[piece].to(self.device)                        # (B, A)
        actions = u[:, None, :].expand(self.n_envs, int(planning_horizon), self.action_dim).contiguous()
        out = {"actions": actions.cpu(), "best_cost": torch.zeros(self.n_envs), "predictions": self._rollout_final_actions(info_dict, actions)}
        self.solve_records.append({"level": int(getattr(self, "level", 2)), "horizon": int(planning_horizon), "num_samples": 1, "n_iters": [0] * self.n_envs, "wall_clock": time.time() - t0, "wall_clock_per_env": [time.time() - t0] * self.n_envs, "pieces": piece.tolist()})
        return out
