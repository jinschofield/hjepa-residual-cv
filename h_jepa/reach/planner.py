"""Reachability-grounded hierarchical planner (Nov 19, 2026), in the frozen level-1 latent space of an H-JEPA checkpoint.

Top level: an ID-WM-style implicit-dynamics generator p(g | z_t, delta) proposes M subgoals delta blocks ahead (sample-and-rank; the
real goal is always a candidate too).  Low level: CEM over raw action blocks a_{t..t+delta-1} with either the authors' deterministic
level-1 predictor or an Epic-style flow-matching predictor (N sampled futures, cost on their mean, optional variance term).
Subgoal choice: the k_top candidates by progress ||g - z_goal||^2 are each solved by the low level; the planner keeps
    argmin_g  ||g - z_goal||^2 + w_feas * c(g),     c(g) = the low level's best achieved ||z_hat_{t+delta} - g||^2  (w_feas = 0: progress only)
and returns the whole delta-block plan (execute all of it, then replan) so that reachability is well defined per call.
Diagnostics (REACH_DIAG=<path>): per call, the chosen subgoal's progress and c(g), the plan's predicted commit state, and at the next call
the realised distance to the previous subgoal and to the previous predicted commit state.

Eval config: solver._target_ ends with ReachHierarchicalSolver; cfg.solver.reach holds {gen_ckpt, flow_ckpt, delta, n_subgoals, k_top,
w_feas, low (det|flow), n_flow, beta, pop, elites, rounds, top (gen|goal), exec_blocks}; cfg.solver.solvers.level1 is the usual CEM/GD entry
(used only for configure()).  receding_horizon in hierarchical_plan_config should equal delta (or exec_blocks)."""
import os, json, math, torch
from hierarchical_solver import HierarchicalSolver, LevelCostModel
from reach.cfm import CondFlow


def _load_flow(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False); a = ck["args"]; D = ck["D"]
    if "dmax" in a: m = CondFlow(D, n_cond=1, n_out=1, width=a["width"], depth=a["depth"], n_delta=a["dmax"])
    else: m = CondFlow(D, n_cond=a["H"] + a["K"], n_out=a["K"], width=a["width"], depth=a["depth"])
    m.load_state_dict(ck["state_dict"]); return m.to(device).eval(), a


class ReachHierarchicalSolver(HierarchicalSolver):
    def __init__(self, level_solvers, level_models, reach):
        super().__init__(level_solvers=level_solvers, level_models=level_models)
        self.r = dict(reach); dev = next(level_models[0].parameters()).device; self.dev = dev
        self.gen = self.flow = None; self.flow_args = None
        if self.r.get("top", "gen") == "gen": self.gen, _ = _load_flow(self.r["gen_ckpt"], dev)
        if self.r.get("low", "det") == "flow": self.flow, self.flow_args = _load_flow(self.r["flow_ckpt"], dev)
        self.delta = int(self.r.get("delta", 2)); self.hist = None; self.prev = None; self.g = torch.Generator(device=dev); self.g.manual_seed(int(self.r.get("seed", 0)))
        self.diag_path = os.environ.get("REACH_DIAG"); self.calls = 0

    def configure(self, *, action_space, n_envs, config):
        super().configure(action_space=action_space, n_envs=n_envs, config=config)
        if getattr(self, "flat_solver", None) is not None: self.flat_solver.configure(action_space=action_space, n_envs=n_envs, config=self._level_plan_config(1), level=1)
        lo = torch.as_tensor(action_space.low, dtype=torch.float32).reshape(n_envs, -1)[0]; hi = torch.as_tensor(action_space.high, dtype=torch.float32).reshape(n_envs, -1)[0]
        st = self.r.get("_action_stats")                                                                   # the policy de-normalises the solver's actions: plan in z-scored units
        if st is not None:
            mean, std = torch.as_tensor(st["mean"], dtype=torch.float32).ravel(), torch.as_tensor(st["std"], dtype=torch.float32).ravel()
            lo, hi = (lo - mean) / std, (hi - mean) / std; print(f"reach: action box in normalised units {lo.min():.2f}..{hi.max():.2f}", flush=True)
        cs = float(self.r.get("clip_scale", 1.0)); mid, half = (lo + hi) / 2, (hi - lo) / 2; lo, hi = mid - cs * half, mid + cs * half   # the authors' level 1 clips nothing (their torques saturate 50% of the time); clip_scale > 1 widens the box
        blk = int(self._level_plan_config(1).action_block); self.a_lo = lo.repeat(blk).to(self.dev); self.a_hi = hi.repeat(blk).to(self.dev); self.A = int(self.a_lo.numel())

    def _sched(self, T, steps_taken, eval_budget):
        """The released policy shrinks the planning horizon as the budget runs out (get_planning_horizon); without it a plan that targets the goal
        beyond the episode's end has no reason to arrive in time (Push-T: budget 90 steps, flat horizon 75 steps)."""
        from stable_worldmodel.solver.solver import get_planning_horizon
        pc = self._level_plan_config(1); ri = int(pc.receding_horizon) * int(pc.action_block)
        try: return max(1, int(get_planning_horizon(configured_horizon=int(T), replanning_interval=ri, steps_taken=steps_taken, eval_budget=eval_budget)))
        except Exception: return int(T)

    # ------------------------------------------------------------------ models
    def _hist(self, z, steps_taken):
        """keep the last 3 observed level-1 latents per env for the flow predictor's history; reset at an episode's first call."""
        if steps_taken == 0 or self.hist is None or self.hist.shape[0] != z.shape[0]: self.hist = z[:, None].repeat(1, 3, 1)
        else: self.hist = torch.cat([self.hist[:, 1:], z[:, None]], 1)
        return self.hist

    def _predict_end(self, z, hist, acts, ex=1):
        """acts (B, P, T, A) raw action blocks -> predicted end state (B, P, D) [and per-sample ends (B, P, N, D) for the flow], plus the state after `ex` blocks."""
        j1 = self.level_models[0]; B, P, T, _ = acts.shape; ae = j1.action_embed(acts.reshape(B * P, T, -1)).float()
        if self.flow is None:
            ctx = z[:, None].expand(B, P, -1).reshape(B * P, 1, -1); first = None; preds = []
            for k in range(T):
                nxt = j1.predict(ctx[:, -1:], ae[:, k : k + 1])[:, -1].float(); preds.append(nxt); ctx = torch.cat([ctx, nxt[:, None]], 1)
            return preds[-1].view(B, P, -1), None, preds[min(ex, T) - 1].view(B, P, -1)
        K = self.flow_args["K"]; N = int(self.r.get("n_flow", 8))
        ae_k = torch.cat([ae, ae[:, -1:].expand(-1, max(0, K - T), -1)], 1)[:, :K] if T != K else ae
        h = hist[:, None].expand(B, P, -1, -1).reshape(B * P, hist.shape[1], -1)
        S = self.flow.sample(torch.cat([h, ae_k], 1), N, nfe=int(self.r.get("nfe", 4)), generator=self.g)          # (B*P, N, K, D)
        ends = S[:, :, min(T, K) - 1].view(B, P, N, -1); return ends.mean(2), ends, S[:, :, min(ex, K) - 1].mean(1).view(B, P, -1)

    def _low_level(self, z, hist, goals, T=None):
        """CEM over raw action blocks toward goals (B, D): returns best actions (B, T, A), best cost (B,), predicted state after exec_blocks (B, D)."""
        B = z.shape[0]; T = T or self.delta; ex = min(int(self.r.get("exec_blocks", self.delta)), T); P = int(self.r.get("pop", 300)); E = int(self.r.get("elites", 30)); R = int(self.r.get("rounds", 30)); beta = float(self.r.get("beta", 0.0))
        mean = ((self.a_lo + self.a_hi) / 2).expand(B, T, -1).clone(); std = ((self.a_hi - self.a_lo) / 2).expand(B, T, -1).clone()
        best_c = torch.full((B,), float("inf"), device=self.dev); best_a = mean.clone(); best_end = z.clone()
        with torch.no_grad(): self._zero_cost = ((self._predict_end(z, hist, mean[:, None], ex=ex)[0][:, 0] - goals) ** 2).sum(-1)   # reference: the mid-box (zero) action plan
        for r in range(R):
            x = (mean[:, None] + std[:, None] * torch.randn(B, P, T, self.A, device=self.dev, generator=self.g)).clamp(self.a_lo, self.a_hi)
            with torch.no_grad():
                end, ends, commit = self._predict_end(z, hist, x, ex=ex)
                c = ((end - goals[:, None]) ** 2).sum(-1)                                                                     # (B, P)
                if ends is not None and beta: c = c - beta * ends.var(2).mean(-1)
            cm, ci = c.min(1); imp = cm < best_c; ar = torch.arange(B, device=self.dev)
            best_a[imp] = x[ar, ci][imp]; best_end[imp] = commit[ar, ci][imp]; best_c = torch.minimum(best_c, cm)
            idx = c.topk(E, 1, largest=False).indices; el = torch.gather(x, 1, idx[:, :, None, None].expand(B, E, T, self.A))
            mean, std = el.mean(1), el.std(1).clamp_min(1e-3)
        return best_a, best_c, best_end

    def _low_level_gd(self, z, hist, goals, T=None):
        """AdamW on raw action blocks (the authors' level-1 optimiser): num_samples parallel starts from the box centre with var_scale noise,
        n_gd steps at lr, clipped to the box every step; cost = ||z_hat_{t+T} - g||^2 under the deterministic predictor or the flow's sample
        mean with common random numbers. Returns best actions (B, T, A), best cost (B,), predicted state after exec_blocks (B, D)."""
        B = z.shape[0]; T = T or self.delta; ex = min(int(self.r.get("exec_blocks", self.delta)), T); P = int(self.r.get("gd_samples", 25)); steps = int(self.r.get("gd_steps", 90)); lr = float(self.r.get("gd_lr", 0.06)); beta = float(self.r.get("beta", 0.0))
        mid = (self.a_lo + self.a_hi) / 2; half = (self.a_hi - self.a_lo) / 2
        x = (mid + float(self.r.get("gd_var_scale", 1.0)) * half * torch.randn(B, P, T, self.A, device=self.dev, generator=self.g)).clamp(self.a_lo, self.a_hi); x[:, 0] = mid
        x = x.detach().requires_grad_(True); opt = torch.optim.AdamW([x], lr=lr)
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=self.g, device=self.dev)); best_c = torch.full((B,), float("inf"), device=self.dev); best_a = x[:, 0].detach().clone(); best_end = z.clone()
        with torch.no_grad(): self._zero_cost = ((self._predict_end(z, hist, mid.expand(B, 1, T, -1), ex=ex)[0][:, 0] - goals) ** 2).sum(-1)
        crn = bool(self.r.get("gd_crn", False))                                                                                 # common random numbers let GD exploit the sampler (AntMaze: realised/predicted shortfall 56x); off by default
        patience, rel, min_its = int(self.r.get("gd_patience", 5)), float(self.r.get("gd_rel_delta", 0.01)), int(self.r.get("gd_min_its", 5))   # the authors' early stop: 5 rounds without a 1% improvement of the mean best cost
        best_score, stalled = float("inf"), 0
        for it in range(steps):
            if crn: self.g.manual_seed(seed)
            with torch.enable_grad():
                end, ends, commit = self._predict_end(z, hist, x, ex=ex)
                c = ((end - goals[:, None]) ** 2).sum(-1)
                if ends is not None and beta: c = c - beta * ends.var(2).mean(-1)
                loss = c.sum(); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                x.clamp_(self.a_lo, self.a_hi); cm, ci = c.detach().min(1); imp = cm < best_c; ar = torch.arange(B, device=self.dev)
                best_a[imp] = x.detach()[ar, ci][imp]; best_end[imp] = commit.detach()[ar, ci][imp]; best_c = torch.minimum(best_c, cm)
                score = float(best_c.mean())
                if score < best_score * (1 - rel): best_score, stalled = score, 0
                else:
                    stalled += 1
                    if patience > 0 and it + 1 >= min_its and stalled >= patience: break
        self._gd_iters = it + 1; self.g.manual_seed(seed + 1)
        return best_a, best_c, best_end

    def _low_level_flat(self, goals, T, info_dict, steps_taken, eval_budget):
        """The authors' FLAT path: their GradientSolver on the raw level-1 JEPA (JEPA.get_cost: the rollout encodes the observation pixels itself),
        with the subgoal passed as goal_embed_0 (B, 1, D) so only the goal differs from the released flat planner."""
        li = {k: v for k, v in info_dict.items()}; li["goal_embed_0"] = goals[:, None].detach()
        with torch.enable_grad(): res = self.flat_solver.solve(info_dict=li, planning_horizon=int(T), steps_taken=steps_taken, eval_budget=eval_budget)
        a = res["actions"].to(self.dev); c = res["best_cost"].to(self.dev).float(); pe = res["predictions"]["predicted_embed_0"]; pe = pe[:, 0] if pe.ndim == 4 else pe
        ex = min(int(self.r.get("exec_blocks", self.delta)), int(T)); commit = pe[:, min(ex, pe.shape[1] - 1)].to(self.dev).float()
        self._zero_cost = torch.full_like(c, float("nan")); return a, c, commit

    def _low_level_chain2(self, goals, goals2, T, info_dict, obs, steps_taken, eval_budget):
        """H-JEPA's level-1 protocol: the authors' solver plans 2*delta blocks, scored at blocks delta and 2*delta against the chosen chain's first
        two subgoals (subgoal_steps gather, cost_last_n 2), and only the first delta blocks are executed."""
        D = self.delta; li = dict(info_dict); li["embed_0"] = obs; li["action_cost_weight"] = 0.0
        li["goal_embed_0"] = torch.stack([goals, goals2], 1); li["goal_embed_0_level"] = 1; li["goal_embed_0_in_upper_space"] = True; li["dense_upper_goal_projection"] = True
        li["subgoal_steps"] = torch.tensor([[D, 2 * D]] * goals.shape[0], dtype=torch.long); li["cost_last_n"] = 2
        import dataclasses
        sv = self.level_solvers[1]; old_cfg = sv._config; sv._config = dataclasses.replace(old_cfg, cost_last_n=2)   # Nov 21: GradientSolver.solve overwrites info_dict["cost_last_n"] from its (frozen) config, 1 in the l1 configs; two gathered states need a window of 2
        try:
            with torch.enable_grad(): res = sv.solve(info_dict=li, planning_horizon=int(2 * D), steps_taken=steps_taken, eval_budget=eval_budget)
        finally: sv._config = old_cfg
        a = res["actions"].to(self.dev); c = res["best_cost"].to(self.dev).float(); pe = res["predictions"]["predicted_embed_0"]; pe = pe[:, 0] if pe.ndim == 4 else pe
        commit = pe[:, min(D, pe.shape[1] - 1)].to(self.dev).float(); self._zero_cost = torch.full_like(c, float("nan")); return a, c, commit

    def _low_level_authors(self, goals, T, info_dict, obs, steps_taken, eval_budget):
        """The authors' own level-1 solver (cfg.solver.solvers.level1 on LevelCostModel, their rollout and criterion), aimed at `goals` (B, D) in the
        level-1 space, exactly as HierarchicalSolver does for a goal measured at level 1. Returns actions (B, T, A), best cost (B,), commit state (B, D)."""
        li = dict(info_dict); li["embed_0"] = obs; li["action_cost_weight"] = 0.0; li["goal_embed_0"] = goals[:, None]; li["goal_embed_0_level"] = 1; li["goal_embed_0_in_upper_space"] = False; li["dense_upper_goal_projection"] = False
        with torch.enable_grad(): res = self.level_solvers[1].solve(info_dict=li, planning_horizon=int(T), steps_taken=steps_taken, eval_budget=eval_budget)   # solve() runs under no_grad; the GD solver needs gradients
        a = res["actions"].to(self.dev); c = res["best_cost"].to(self.dev).float(); pe = res["predictions"]["predicted_embed_0"]; pe = pe[:, 0] if pe.ndim == 4 else pe
        ex = min(int(self.r.get("exec_blocks", self.delta)), int(T)); commit = pe[:, min(ex, pe.shape[1] - 1)].to(self.dev).float()
        self._zero_cost = torch.full_like(c, float("nan")); return a, c, commit

    # ------------------------------------------------------------------ planning call
    def solve(self, info_dict, steps_taken, eval_budget):
        if os.environ.get("REACH_DUMP") and steps_taken == 0 and not getattr(self, "_dumped", False):      # Nov 21: one planning call's inputs for an offline A/B against the released flat planner
            torch.save({"info_dict": {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in info_dict.items()}, "steps_taken": steps_taken, "eval_budget": eval_budget, "plan_config": self._level_plan_config(1)}, os.environ["REACH_DUMP"]); self._dumped = True
        with torch.no_grad():
            obs = self._encode_all_levels(info_dict=info_dict, key="pixels")["embed_1"]; goal = self._encode_all_levels(info_dict=info_dict, key="goal")["embed_1"]
            z = obs[:, -1].float(); zg = goal[:, -1].float(); B = z.shape[0]; hist = self._hist(z, steps_taken)
            rec = {"steps_taken": int(steps_taken), "obs_goal_d2": (zg - z).pow(2).sum(-1).tolist()}
            if self.prev is not None and steps_taken > 0 and self.prev["B"] == B:                                             # reachability of the previous call
                rec["prev_subgoal_d2_now"] = (z - self.prev["g"]).pow(2).sum(-1).tolist(); rec["prev_subgoal_d2_then"] = self.prev["g_d2"]
                rec["prev_commit_pred_err"] = (z - self.prev["commit"]).pow(2).sum(-1).tolist(); rec["prev_low_cost"] = self.prev["c"]
            # candidates: the first subgoals of M generator chains of length L (each step samples one subgoal delta blocks ahead of the previous one,
            # as ID-WM's H_hi subgoals); a chain's progress is its closest approach to the goal; the goal itself is a candidate when within reach
            if self.gen is not None:
                M = int(self.r.get("n_subgoals", 32)); L = int(self.r.get("chain_len", 1)); d = torch.full((B * M,), self.delta, device=self.dev, dtype=torch.long); nfe = int(self.r.get("nfe", 4))
                G = self.gen.sample(z[:, None], M, nfe=nfe, delta=d[:B], generator=self.g)[:, :, 0]                                  # (B, M, D) first subgoals
                cur = G.reshape(B * M, -1); chain_best = ((G - zg[:, None]) ** 2).sum(-1); chain = [G]                                 # (B, M)
                for _ in range(L - 1):
                    cur = self.gen.sample(cur[:, None], 1, nfe=nfe, delta=d, generator=self.g)[:, 0, 0]; chain.append(cur.view(B, M, -1))
                    chain_best = torch.minimum(chain_best, ((cur.view(B, M, -1) - zg[:, None]) ** 2).sum(-1))
                self._chain2 = torch.cat([chain[1] if L > 1 else chain[0], zg[:, None]], 1)                                        # second subgoal of every chain (+ goal for the goal candidate)
                radius2 = ((G - z[:, None]) ** 2).sum(-1).median(1).values                                                          # (B,)
                G = torch.cat([G, zg[:, None]], 1); goal_ok = ((zg - z) ** 2).sum(-1) <= radius2
                prog = torch.cat([chain_best, torch.where(goal_ok, torch.zeros(B, device=self.dev), torch.full((B,), float("inf"), device=self.dev))[:, None]], 1)   # (B, M+1)
            else:
                G = zg[:, None]; goal_ok = torch.ones(B, dtype=torch.bool, device=self.dev); prog = ((G - zg[:, None]) ** 2).sum(-1)
            w = float(self.r.get("w_feas", 1.0)); k = 1 if w == 0 else min(int(self.r.get("k_top", 4)), G.shape[1])
            top = prog.topk(k, 1, largest=False).indices                                                                            # (B, k)
            best = torch.full((B,), float("inf"), device=self.dev); out_a = None; out_g = None; out_c = None; out_commit = None; out_prog = None
            for j in range(k):
                gj = torch.gather(G, 1, top[:, j, None, None].expand(B, 1, G.shape[-1]))[:, 0]
                T = int(self.r.get("horizon_blocks", self.delta)) if self.gen is None else self.delta
                if self.r.get("horizon_schedule", True): T = self._sched(T, steps_taken, eval_budget)
                opt = self.r.get("opt", "cem")
                if opt == "chain2" and self.gen is not None:
                    g2 = torch.gather(self._chain2, 1, top[:, j, None, None].expand(B, 1, G.shape[-1]))[:, 0]
                    a, c, end = self._low_level_chain2(gj, g2, T, info_dict, obs, steps_taken, eval_budget)
                elif opt == "authors": a, c, end = self._low_level_authors(gj, T, info_dict, obs, steps_taken, eval_budget)
                elif opt == "flat": a, c, end = self._low_level_flat(gj, T, info_dict, steps_taken, eval_budget)
                else: a, c, end = (self._low_level_gd if opt == "gd" else self._low_level)(z, hist, gj, T=T)
                pj = torch.gather(prog, 1, top[:, j, None])[:, 0]
                # ID-WM criterion: the chain's closest approach to the goal (progress-only) or that plus the predicted shortfall at the first subgoal
                score = pj + w * c
                imp = score < best; best = torch.where(imp, score, best)
                if out_a is None: out_a, out_g, out_c, out_commit, out_prog = a.clone(), gj.clone(), c.clone(), end.clone(), pj.clone()
                else: out_a[imp], out_g[imp], out_c[imp], out_commit[imp], out_prog[imp] = a[imp], gj[imp], c[imp], end[imp], pj[imp]
            self.prev = {"B": B, "g": out_g, "g_d2": (out_g - z).pow(2).sum(-1).tolist(), "commit": out_commit, "c": out_c.tolist()}
            rec.update(chosen_progress_d2=out_prog.tolist(), chosen_low_cost=out_c.tolist(), gd_iters=getattr(self, "_gd_iters", None), pred_end_goal_d2=((out_commit - zg) ** 2).sum(-1).tolist(), chosen_is_goal=(out_g == zg).all(-1).tolist(), goal_in_reach=goal_ok.tolist(), delta=self.delta)
            if self.diag_path:
                with open(self.diag_path, "a") as fh: fh.write(json.dumps(rec) + "\n")
            self.calls += 1
            if self.calls % 50 == 0: print(f"metrics reach: {self.calls} calls, mean low-level cost {out_c.mean():.4f}, progress {out_prog.mean():.4f}", flush=True)
            ex = int(self.r.get("exec_blocks", self.delta)); return {"actions": out_a[:, :ex].detach().cpu()}


def build_reach_solver(cfg, model):
    import hydra
    j1 = model.get_level(1); lvl = LevelCostModel(model=j1, upper_models=[])
    solver1 = hydra.utils.instantiate(cfg.solver.solvers["level1"], model=lvl); r = dict(cfg.solver.reach)
    flat_solver = hydra.utils.instantiate(cfg.solver.solvers["level1"], model=j1)                          # the released flat planner's object: solver on the raw level-1 JEPA
    na = getattr(model, "normalizer_artifact", None)
    if isinstance(na, dict) and "action" in na.get("stats", {}): r["_action_stats"] = {"mean": na["stats"]["action"]["mean"], "std": na["stats"]["action"]["std"]}
    out = ReachHierarchicalSolver(level_solvers={1: solver1}, level_models=[j1], reach=r); out.flat_solver = flat_solver; return out
