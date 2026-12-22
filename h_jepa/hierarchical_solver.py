
"""Hierarchical planner: one gradient solver per level of a hierarchical world model, planned top-down."""

from collections.abc import Mapping
from typing import Any

import json
import os
import gymnasium as gym
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from stable_worldmodel.solver.solver import (
    num_planning_calls,
    planning_call_index,
    decreasing_horizon_schedule,
)



_ADAPT_HIST = {}                                                            # Nov 3: the adaptive-length rule's running error history, per process


def _l1_noise(z):
    """M2 (Nov 2): z + sigma * std(z over features) * N(0, 1), sigma = env HJEPA_L1_NOISE (default 0 = unchanged)."""
    import os as _os
    sig = float(_os.environ.get("HJEPA_L1_NOISE", "0") or 0)
    if sig <= 0 or not torch.is_tensor(z): return z
    return z + sig * z.float().std(dim=-1, keepdim=True).to(z.dtype) * torch.randn_like(z)

def build_hierarchical_solver(cfg: Any, model: Any) -> "HierarchicalSolver":
    """Build one GradientSolver per level from cfg.solver.solvers.levelN."""
    if str(cfg.solver.get('_target_', '')).endswith('ReachHierarchicalSolver'):          # Nov 19: reachability-grounded planner in the level-1 latent space
        from reach.planner import build_reach_solver
        return build_reach_solver(cfg, model)
    level_models = [model.get_level(level) for level in range(1, model.num_levels + 1)]
    level_solvers = {}
    for level, level_model in enumerate(level_models, start=1):
        adapted_model = LevelCostModel(
            model=level_model,
            upper_models=level_models[level:],
        )
        level_solvers[level] = hydra.utils.instantiate(
            cfg.solver.solvers[f'level{level}'], model=adapted_model
        )

    return HierarchicalSolver(level_solvers=level_solvers, level_models=level_models)


class HierarchicalSolver:
    """Hierarchical wrapper that orchestrates one child solver per model level.

    Args:
        level_solvers: Mapping from 1-based level index to initialized solver.
        level_models: Per-level JEPA models of the hierarchical model, level 1 first.
    """

    def __init__(
        self,
        level_solvers: Mapping[int, Any],
        level_models: list[Any],
    ) -> None:
        self.level_solvers = dict(level_solvers)
        self.level_models = level_models

        self._n_envs: int | None = None
        self._action_dim: int | None = None
        self._config: Any = None

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
        """Configure all child solvers with shared environment settings."""
        self._n_envs = n_envs
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))

        for level in sorted(self.level_solvers):
            self.level_solvers[level].configure(
                action_space=action_space,
                n_envs=n_envs,
                config=self._level_plan_config(level),
                level=level,
            )

    @property
    def n_envs(self) -> int:
        """Number of parallel environments."""
        return self._n_envs

    @property
    def action_dim(self) -> int:
        """Flattened action dimension including action_block grouping."""
        return self._action_dim * self._level_plan_config(1).action_block

    @property
    def horizon(self) -> int:
        """Planning horizon in timesteps."""
        return self._level_plan_config(1).horizon

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        """Make solver callable, forwarding to solve()."""
        return self.solve(*args, **kwargs)

    def solve(self, info_dict: dict, steps_taken: int, eval_budget: int) -> dict:
        """One planning call. With the top segmented level's force_dur == 'ppe' (Nov 15, predicted-performance-error rule after Meirhaeghe,
        J. Neurosci. 2026): plan the whole stack once per candidate segment length, longest first; the lower level's final planning cost for
        the handed-down subgoal is its predicted performance error (distance between its predicted end state and the desired one, before
        anything is executed). Per env, keep the longest length whose log PPE is at or below the running quantile HJEPA_PPE_Q (default 0.5)
        of every PPE seen so far in this evaluation; if none qualifies, the length with the lowest PPE. Warm-up (first 10 samples): the
        middle length. Everything else goes through _solve_pass unchanged."""
        segm = [m for m in self.level_models if hasattr(m, 'seg_d_max')]
        top = self.level_models[-1]
        if not segm or getattr(top, 'force_dur', None) != 'ppe':
            return self._solve_pass(info_dict, steps_taken, eval_budget)
        lo, hi = int(top.seg_d_min), int(top.seg_d_max); mid = (lo + hi) // 2; cands = list(range(hi, lo - 1, -1))
        q = float(os.environ.get('HJEPA_PPE_Q', '0.5') or 0.5); hist = _ADAPT_HIST.setdefault('ppe', []); counts = _ADAPT_HIST.setdefault('ppe_counts', {})
        runs = []
        for d in cands:
            for m in segm: m.force_dur = d; m._call_dur = d
            out = self._solve_pass(info_dict, steps_taken, eval_budget)
            cost = self._last_l1_cost.detach().float().cpu()                                                     # (B,) the lower level's predicted performance error
            runs.append((d, out['actions'], cost, getattr(self, '_l1_pred_blocks', None), getattr(self, '_exec_blocks', None)))
        for m in segm: m.force_dur = 'ppe'
        B = runs[0][2].shape[0]; C = torch.stack([r[2] for r in runs], 1); L = torch.log(C.clamp_min(1e-8))        # (B, n)
        hist.extend(L.reshape(-1).tolist())
        if len(hist) >= 10 * len(cands):
            thr = torch.quantile(torch.tensor(hist), q); ok = L <= thr                                                 # (B, n), candidates longest first
            first_ok = torch.where(ok.any(1), ok.float().argmax(1), C.argmin(1)); pick = first_ok
        else:
            pick = torch.full((B,), cands.index(mid), dtype=torch.long)
        dsel = torch.tensor(cands)[pick]
        for v in dsel.tolist(): counts[v] = counts.get(v, 0) + 1
        n = sum(counts.values())
        if n % 50 == 0: print(f"metrics ppe lengths after {n} choices: {dict(sorted(counts.items()))} (threshold on log PPE at q={q}, {len(hist)} samples)", flush=True)
        k = int(dsel.min().item()); pl = pick.tolist()
        acts = torch.stack([runs[pl[e]][1][e, :k] for e in range(B)], 0)                                               # (B, k, A): per env, the first k blocks of its chosen run
        preds = [r[3] for r in runs]
        if all(torch.is_tensor(p) for p in preds): self._l1_pred_blocks = torch.stack([preds[pl[e]][e, :k] for e in range(B)], 0)
        self._exec_blocks = k
        return {'actions': acts}

    def _solve_pass(
        self,
        info_dict: dict,
        steps_taken: int,
        eval_budget: int,
    ) -> dict:
        """Plan top-down: each level's predicted latents become the goals of the level below.

        A level with planning horizon 1 (other than level 1) is skipped. Each planned level then
        takes its goal from one of two sources:
          - no plan from the level above (top level, or every level above was skipped): the real
            goal, measured at this level or, through skipped levels with
            ``horizon_one_goal_cost_space='upper'``, at the highest of them;
          - the level above planned: its first predicted latent (and macro-action), measured in
            the upper level's space.
        """
        subgoal_latents = None
        subgoal_actions = None
        subgoal_durs = None          # segmented upper level: predicted length (level-1 blocks) of each planned segment
        self._dense_exec = False
        self._event_trigger = True
        skipped_goal_level = None
        # Tracks whether the level above was anchored to the true goal at its last step.
        # True for the top level (trivially), and propagates down only when the substitution
        # is performed — so lower levels only anchor when the entire chain above is consistent.
        upper_anchored = True
        horizon_schedules = self._horizon_schedules(eval_budget=eval_budget)
        call_idx = planning_call_index(
            replanning_interval=self._replanning_interval(),
            steps_taken=steps_taken,
        )
        obs_embeddings = self._encode_all_levels(info_dict=info_dict, key='pixels')
        goal_embeddings = self._encode_all_levels(info_dict=info_dict, key='goal')
        if os.environ.get('HJEPA_DUMP'):                      # Nov 29: save the encoded observation and goal of every planning call (all levels), for offline checks on the evaluation tasks
            import torch as _t
            if not hasattr(self, '_dump'): self._dump = []
            self._dump.append({'steps_taken': int(steps_taken), 'obs': {k: v.detach().float().cpu() for k, v in obs_embeddings.items() if _t.is_tensor(v)},
                               'goal': {k: v.detach().float().cpu() for k, v in goal_embeddings.items() if _t.is_tensor(v)}})
            if len(self._dump) % 25 == 0 or int(steps_taken) == 0: _t.save(self._dump, os.environ['HJEPA_DUMP'])

        for m in self.level_models:                                   # control: random planning duration, one draw per call ('random' = every trained length; 'random:2,3' = from that set)
            _fd = getattr(m, 'force_dur', None)
            if isinstance(_fd, str) and _fd.startswith('random'):
                _ch = [int(x) for x in _fd.split(':')[1].split(',')] if ':' in _fd else list(range(int(m.seg_d_min), int(m.seg_d_max) + 1))
                m._call_dur = _ch[int(torch.randint(len(_ch), (1,)).item())]
            elif _fd in ('adapt', 'adaptdown'):                           # Nov 3/4: uncertainty-adaptive length, per env, from level 1's realised prediction error
                m._call_dur = self._adaptive_length(obs_embeddings, int(m.seg_d_min), int(m.seg_d_max), steps_taken, down=(_fd == 'adaptdown'))
            elif _fd == 'adaptup':                                        # Nov 5: looking up: the TOP level's realised error decides the segment length below it (high error -> shortest)
                m._call_dur = self._adaptive_length_up(obs_embeddings, int(m.seg_d_min), int(m.seg_d_max), steps_taken)
            elif _fd == 'event':                                          # Nov 4: held middle length; the top level re-plans only when level 1's realised error is high
                mid = (int(m.seg_d_min) + int(m.seg_d_max)) // 2; m._call_dur = mid
                self._event_mode = True
                d = self._adaptive_length(obs_embeddings, int(m.seg_d_min), int(m.seg_d_max), steps_taken, down=True, count=False)
                self._event_trigger = bool((d < mid).any()) or steps_taken == 0
        _wp_top = None
        top_log = None
        if os.environ.get('HJEPA_DIAG'):                      # ambition diagnostics at the top level (per planning call)
            Lt = len(self.level_models); o = obs_embeddings[f'embed_{Lt}'][:, -1].cpu(); gg = goal_embeddings[f'embed_{Lt}'][:, -1].cpu()   # solver predictions are returned on the cpu
            prev = getattr(self, '_diag_prev_subgoal', None)
            top_log = {'steps_taken': int(steps_taken), 'call_idx': int(call_idx), 'obs_goal_dist': float(((o - gg) ** 2).mean()),
                       'realised_prev_subgoal_dist': (float(((o - prev) ** 2).mean()) if (prev is not None and steps_taken > 0) else None)}
            self._diag_prev_subgoal = None
        top = len(self.level_models)
        for level in range(top, 0, -1):
            level_cfg = self._level_plan_config(level)
            planning_horizon = horizon_schedules[level][call_idx]
            if level == top and top > 1 and getattr(self, '_event_mode', False):
                st = _ADAPT_HIST.setdefault('event', {'calls': 0, 'top': 0}); st['calls'] += 1
                cache = getattr(self, '_top_cache', None)
                if cache is not None and not self._event_trigger and cache[0].shape[-2] > 2 and cache[1].shape[1] > 1:
                    # keep the previous top-level plan: drop the segment that was executed, hand the next waypoint down (time axis: -2 for latents, 1 for actions and lengths)
                    lat, act, dur = cache
                    lat = torch.cat([lat.narrow(-2, 0, 1), lat.narrow(-2, 2, lat.shape[-2] - 2)], -2); act = act[:, 1:]; dur = None if dur is None else dur[:, 1:]
                    self._top_cache = (lat, act, dur); subgoal_latents, subgoal_actions, subgoal_durs = lat, act, dur
                    upper_anchored = False; skipped_goal_level = None
                    if st['calls'] % 50 == 0: print(f"metrics event replans: top solved {st['top']} of {st['calls']} calls", flush=True)
                    continue
                st['top'] += 1
                if st['calls'] % 50 == 0: print(f"metrics event replans: top solved {st['top']} of {st['calls']} calls", flush=True)

            if level > 1 and planning_horizon == 1:
                # A one-step upper plan produces no useful subgoal for the lower
                # level, so skip that solve and pass through an actual goal.
                # 'upper' keeps the goal of the highest skipped level so a chain of
                # skipped levels projects the lower plan all the way up to it.
                skipped_goal_level = (
                    (skipped_goal_level or level)
                    if level_cfg.horizon_one_goal_cost_space == 'upper' else None
                )
                subgoal_latents = None
                subgoal_actions = None
                continue

            level_info = dict(info_dict)
            level_info['embed_0'] = obs_embeddings[f'embed_{level}']
            if level > 1: level_info['lower_embed_0'] = obs_embeddings[f'embed_{level - 1}']     # explicit-lower-action (residual) levels compose the level below from here
            level_info['action_cost_weight'] = level_cfg.action_cost_weight

            if subgoal_latents is None:
                # No plan from the level above: this is the top level, or every level above
                # was skipped (horizon 1). Aim at the real goal. It is measured at this level,
                # unless skipped levels with horizon_one_goal_cost_space='upper' passed down a
                # higher level; then every predicted step is encoded up to that level
                # (stride 1) and compared with the real goal there. This is also how the
                # _project configs measure level-1 cost in a level-k latent.
                goal_level = skipped_goal_level or level
                level_info['goal_embed_0'] = goal_embeddings[f'embed_{goal_level}']
                level_info['goal_embed_0_level'] = goal_level
                level_info['goal_embed_0_in_upper_space'] = goal_level > level
                level_info['dense_upper_goal_projection'] = goal_level > level
                this_level_anchored = True
            else:
                # The level above planned: follow its plan. The goal is its first predicted
                # latent (the next waypoint), compared in the upper level's latent space after
                # encoding this level's predictions at the upper level's stride. The upper
                # plan's first macro-action is also a target (used when action_cost_weight > 0).
                num_subgoals = self._level_plan_config(level + 1).num_subgoals
                first_pred_idx = 1 if subgoal_latents.shape[1] > 1 else 0
                first_action_idx = max(0, first_pred_idx - 1)
                includes_last = (first_pred_idx + num_subgoals >= subgoal_latents.shape[1])
                next_goal = subgoal_latents[:, first_pred_idx:first_pred_idx + num_subgoals].clone()
                next_action = subgoal_actions[
                    :,
                    first_action_idx:first_action_idx + num_subgoals,
                ].clone()
                if next_action.shape[1] != next_goal.shape[1]:
                    raise ValueError(
                        f"Level {level}: got {next_action.shape[1]} action "
                        f"subgoals for {next_goal.shape[1]} state subgoals."
                    )
                this_level_anchored = False
                if includes_last and upper_anchored:
                    # The upper planner's last prediction should converge to its goal,
                    # so replace it with the ground truth goal embedding directly.
                    # Only valid if the entire chain above is anchored — otherwise the
                    # upper level was not optimizing toward goal_embeddings[level+1].
                    next_goal[:, -1] = goal_embeddings[f'embed_{level + 1}'].squeeze(1)
                    this_level_anchored = True
                if 'orc_goal' in info_dict and level == len(self.level_models) - 1:              # Dec 1: oracle waypoint: the true route state, encoded as the goal is, replaces the top level's waypoint
                    _oi = {'goal': info_dict['orc_goal']}
                    if 'orc_goal_proprio' in info_dict: _oi['goal_proprio'] = info_dict['orc_goal_proprio']
                    with torch.no_grad(): _oe = self._encode_all_levels(info_dict=_oi, key='goal')[f'embed_{level + 1}'][:, -1].to(next_goal.device, next_goal.dtype)
                    _og = _oe.view(next_goal.shape[0], *([1] * (next_goal.ndim - 2)), -1)
                    if steps_taken == 0 or os.environ.get('HJEPA_ORACLE_DEBUG'):
                        _o0 = obs_embeddings[f'embed_{level + 1}'][:, -1].to(next_goal.device, next_goal.dtype).view(_og.shape); _gg = goal_embeddings[f'embed_{level + 1}'][:, -1].to(next_goal.device, next_goal.dtype).view(_og.shape)
                        print(f"oracle waypoint: |model waypoint - oracle| / |oracle - obs| = {float(((next_goal[:, :1] - _og) ** 2).sum(-1).sqrt().mean() / ((_og - _o0) ** 2).sum(-1).sqrt().mean().clamp_min(1e-8)):.2f} | |oracle - obs| / |goal - obs| = {float(((_og - _o0) ** 2).sum(-1).sqrt().mean() / ((_gg - _o0) ** 2).sum(-1).sqrt().mean().clamp_min(1e-8)):.2f}", flush=True)
                    next_goal = _og.expand_as(next_goal).clone()
                amb = float(os.environ.get('HJEPA_AMBITION', '0') or 0)                       # stretch factor k: waypoint moved to o + k (w - o) along the planner's own direction
                mix = float(os.environ.get('HJEPA_GOALMIX', '0') or 0)                         # goal mix m: the direction (w - o) is rotated toward (g - o); m = 1 points straight at the goal, the distance from o is kept
                if (amb or mix) and level == len(self.level_models) - 1:
                    shp = (next_goal.shape[0], *([1] * (next_goal.ndim - 2)), -1)
                    o_here = obs_embeddings[f'embed_{level + 1}'][:, -1].to(next_goal.device, next_goal.dtype).view(*shp)
                    u = next_goal - o_here                                                           # same device/dtype; broadcasts over sample and subgoal axes
                    if mix:
                        g_here = goal_embeddings[f'embed_{level + 1}'][:, -1].to(next_goal.device, next_goal.dtype).view(*shp)
                        un = u.norm(dim=-1, keepdim=True).clamp_min(1e-8); gd = g_here - o_here; gd = gd / gd.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        d = (1 - mix) * (u / un) + mix * gd; u = un * d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    next_goal = o_here + (amb or 1.0) * u
                level_info['goal_embed_0'] = next_goal
                level_info['goal_action'] = next_action
                level_info['goal_embed_0_in_upper_space'] = True
                if subgoal_durs is not None:
                    # Variable-length segments: level 1 plans exactly the predicted lengths of the next num_subgoals
                    # segments and is scored at their ends (dense projection, gathered at those steps).
                    d = subgoal_durs[:, first_action_idx:first_action_idx + num_subgoals].clamp(min=1)   # (B, k)
                    _replans = eval_budget is None or int(self._config.receding_horizon) < int(eval_budget)
                    this_m = self.level_models[level - 1]
                    if getattr(self.level_models[level], 'lower_dense', False) and hasattr(this_m, 'seg_d_max'):
                        # Nov 3 (step 3): the level above measured its segment in level-1 steps over a dense lifted stream, and this
                        # level is itself segmented.  Decompose the handed-down step count into this level's own segments (as many
                        # of its middle length as fit, then the remainder), force those lengths, plan one segment per piece, and
                        # score at the end of the last piece.  The policy then executes the whole handed-down segment.
                        lo, hi = int(this_m.seg_d_min), int(this_m.seg_d_max); pref = min(hi, max(lo, 2))
                        L = d.sum(1).long().cpu(); pieces = []
                        for Li in L.tolist():
                            q, r = divmod(int(Li), pref); row = [pref] * q + ([r] if r else [])
                            if row and row[-1] < lo: row[-2 if len(row) > 1 else -1] += row.pop() if len(row) > 1 else 0
                            pieces.append(row or [lo])
                        T = max(len(p) for p in pieces)
                        this_m._call_dur = torch.tensor([p + [p[-1]] * (T - len(p)) for p in pieces], dtype=torch.long); this_m.force_dur = 'pieces'
                        level_info['subgoal_steps'] = torch.tensor([[len(p)] for p in pieces], dtype=torch.long)
                        planning_horizon = T
                        self._exec_blocks = int(L.min().item()) if _replans else None; self._dense_exec = True
                    else:
                        steps = d.cumsum(1)
                        level_info['subgoal_steps'] = steps
                        planning_horizon = int(steps[:, -1].max().item())
                        # execute only the first segment when the policy re-plans within the episode (receding horizon shorter than the budget);
                        # an open-loop eval that plans once (DROID: receding_horizon = eval_budget = 36) needs the whole plan (Oct 27 fix)
                        if getattr(self, '_dense_exec', False) and self._exec_blocks:
                            self._exec_blocks = min(self._exec_blocks, int(steps[:, -1].min().item())) if _replans else None   # keep the dense upper level's commit
                        else:
                            self._exec_blocks = int(d[:, 0].min().item()) if _replans else None

            # num_subgoals, upper JEPA stride, and planning_horizon are coupled:
            # after stride-subsampling the level-N rollout (T+1 frames → ceil((T+1)/stride))
            # and dropping the context frame, exactly ceil((T+1)/stride)-1 frames remain to
            # compare against the subgoals. If num_subgoals doesn't match, criterion's
            # expand_as either crashes or — if cost_last_n accidentally equals num_subgoals —
            # silently compares the wrong temporal positions.
            goal_emb = level_info.get('goal_embed_0')
            if (
                level_info.get('goal_embed_0_in_upper_space', False)
                and torch.is_tensor(goal_emb)
                and goal_emb.shape[-2] > 1
                and 'subgoal_steps' not in level_info          # segmented upper level: the subgoals sit at predicted lengths, not on a stride grid
            ):
                _stride = self.level_solvers[level].model.upper_models[0].temporal_stride
                _expected = (planning_horizon + _stride) // _stride - 1
                assert goal_emb.shape[-2] == _expected, (
                    f'Level {level}: {goal_emb.shape[-2]} subgoals but upper temporal_stride={_stride} '
                    f'with planning_horizon={planning_horizon} expects {_expected}'
                )

            if not (level_info.get('goal_embed_0_in_upper_space', False) and 'subgoal_steps' in level_info):
                self._exec_blocks = None
            _lens = os.environ.get('HJEPA_LENSEARCH')                                  # MPC chooses the top-level segment length: plan once per allowed length, keep the lowest predicted cost per env
            _segm = [m for m in self.level_models if hasattr(m, 'seg_d_max')]
            if _lens and level == len(self.level_models) and _segm:
                runs = []
                for _d in [int(x) for x in _lens.replace(';', ',').split(',')]:         # ';' allowed (Slurm --export splits on commas)
                    for m in _segm: m.force_dur = _d
                    runs.append((_d, self.level_solvers[level].solve(info_dict=level_info, planning_horizon=planning_horizon, steps_taken=steps_taken, eval_budget=eval_budget)))
                for m in _segm: m.force_dur = None
                result, _pick = _select_runs_by_cost(runs)
                self._lensearch_hist = getattr(self, '_lensearch_hist', {})
                for _d in _pick.tolist(): self._lensearch_hist[_d] = self._lensearch_hist.get(_d, 0) + 1
                self._lensearch_calls = getattr(self, '_lensearch_calls', 0) + 1
                if self._lensearch_calls % 20 == 0: print(f"metrics lensearch chosen lengths after {self._lensearch_calls} calls: {dict(sorted(self._lensearch_hist.items()))}", flush=True)
            elif os.environ.get('GRASP') == '1' and level == int(os.environ.get('GRASP_LEVEL', 2)):   # Dec 22: GRASP baseline (grasp.py, Psenka et al. 2026) plans this level in place of the gradient planner
                import grasp as _grasp; result = _grasp.solve(self.level_solvers[level], level_info, planning_horizon=planning_horizon, steps_taken=steps_taken, eval_budget=eval_budget)
            else:
                result = self.level_solvers[level].solve(
                    info_dict=level_info,
                    planning_horizon=planning_horizon,
                    steps_taken=steps_taken,
                    eval_budget=eval_budget,
                )
            upper_anchored = this_level_anchored
            skipped_goal_level = None
            subgoal_latents = result['predictions']['predicted_embed_0']
            if level == top and top > 1: _wp_top = (subgoal_latents, int(planning_horizon))            # Dec 5: logging only (HJEPA_WPLOG)
            if top_log is not None and level == len(self.level_models):
                sg = subgoal_latents[:, 0, 1] if subgoal_latents.ndim == 4 else subgoal_latents[:, 1]       # first predicted waypoint
                o = obs_embeddings[f'embed_{level}'][:, -1].cpu(); gg = goal_embeddings[f'embed_{level}'][:, -1].cpu()
                fin = subgoal_latents[:, 0, -1] if subgoal_latents.ndim == 4 else subgoal_latents[:, -1]
                top_log.update(top_horizon=int(planning_horizon), subgoal_from_obs=float(((sg - o) ** 2).mean()), subgoal_to_goal=float(((sg - gg) ** 2).mean()),
                               planned_final_to_goal=float(((fin - gg) ** 2).mean()))
                self._diag_prev_subgoal = sg.detach()
            subgoal_actions = result['actions']
            subgoal_durs = result['predictions'].get('predicted_dur_0', None)
            if level == top and top > 1:                                                                     # Nov 5: remember the top level's first predicted waypoint (for the looking-up rule)
                self._up_prev_subgoal = (subgoal_latents[:, 0, 1] if subgoal_latents.ndim == 4 else subgoal_latents[:, 1]).detach()
            if level == top and getattr(self, '_event_mode', False): self._top_cache = (subgoal_latents, subgoal_actions, subgoal_durs)
            if os.environ.get('HJEPA_DBG_SHAPES'): print(f"DBG solve level={level} horizon={planning_horizon} actions={tuple(subgoal_actions.shape)} durs={None if subgoal_durs is None else tuple(subgoal_durs.shape)} pred_keys={sorted(result['predictions'].keys())[:8]} steps_in_info={'subgoal_steps' in level_info}", flush=True)
            if top_log is not None:                                                      # action statistics of the chosen plan
                acts = result['actions'].detach().float(); A = acts.reshape(-1, acts.shape[-1]).to(os.environ.get('HJEPA_DEVICE', 'cuda'))
                st = {}
                q = self.level_models[level - 1].get_latent_action_queue()
                if torch.is_tensor(q) and q.numel() > 0:
                    q = q.detach().float().to(A.device); mu, sd = q.mean(0), q.std(0).clamp(min=1e-6)
                    if not hasattr(self, '_diag_qnn'): self._diag_qnn = {}
                    if level not in self._diag_qnn:                                                # typical queue-to-queue nearest-neighbour distance (reference)
                        sub = q[torch.randperm(q.shape[0], device=q.device)[:2048]]; d = torch.cdist(sub, q); d[d == 0] = float('inf'); self._diag_qnn[level] = float(d.min(1).values.mean())
                    nn = torch.cdist(A, q).min(1).values
                    st = {'nn_dist': float(nn.mean()), 'nn_dist_over_queue_nn': float(nn.mean() / self._diag_qnn[level]), 'z_norm': float((((A - mu) / sd) ** 2).mean(1).sqrt().mean()), 'dist_to_mean_over_std': float(((A - mu).norm(dim=1) / sd.norm()).mean())}
                st.update(abs_mean=float(A.abs().mean()), sat_frac=float((A.abs() > 0.95).float().mean()), step_change=float((acts[:, 1:] - acts[:, :-1]).abs().mean()) if acts.shape[1] > 1 else None)
                top_log[f'l{level}_actions'] = st

        if os.environ.get('HJEPA_DIAG') and top_log is not None:
            with open(os.environ['HJEPA_DIAG'], 'a') as fh: fh.write(json.dumps(top_log) + '\n')
        actions = result['actions']
        if os.environ.get('HJEPA_WPLOG'):                     # Dec 5: logging only; record the real encoded state, the goal and the top level's chosen waypoints at every planning call
            try: self._wplog_add(info_dict, obs_embeddings, goal_embeddings, _wp_top, steps_taken, getattr(self, '_exec_blocks', None), int(actions.shape[1]))
            except Exception as _e: print(f"wplog error: {_e!r}", flush=True)
        self._last_l1_cost = result.get('best_cost', None)                       # Nov 15: the lowest planned level's predicted performance error (PPE rule)
        if getattr(self, '_exec_blocks', None):
            actions = actions[:, :self._exec_blocks]         # the policy executes the first predicted segment, then replans
        # early-stop rule (HJEPA_EARLYSTOP): keep the level-1 plan's predicted latent after each block, so the policy can compare
        # it with what the encoder actually sees and cut the commit short when the prediction has gone bad
        pe = result['predictions'].get('predicted_embed_0', None)
        if torch.is_tensor(pe):
            pe = pe[:, 0] if pe.ndim == 4 else pe                                   # (B, ctx + horizon, D): context frames first, then one per planned block
            self._l1_pred_blocks = pe[:, -actions.shape[1]:].detach()               # the predictions at the end of each block that may be executed
        return {'actions': actions}

    def _adaptive_length(self, obs_embeddings, d_min, d_max, steps_taken, down=False, count=True):
        """Planning-time density rule (Nov 3): the lower level's realised error at the current state decides the next segment length.
        e = squared error between level 1's prediction for the end of the last executed commit and what the encoder sees now.  log e is
        ranked against every log e seen so far in this evaluation (all envs, all calls); top third -> d_min (uncertain: a close waypoint,
        replan soon), bottom third -> d_max, middle -> the middle length.  Before 30 samples, and at an episode's first call, the middle length."""
        B = obs_embeddings['embed_1'].shape[0]; mid = (d_min + d_max) // 2
        hist = _ADAPT_HIST.setdefault('errors', [])                           # shared across tasks of one evaluation process (Push-T episodes are too short to warm up per task)
        if not hasattr(self, '_adapt_counts'): self._adapt_counts = _ADAPT_HIST.setdefault('counts', {})
        pred = getattr(self, '_l1_pred_blocks', None); d = torch.full((B,), mid, dtype=torch.long)
        if pred is None or steps_taken == 0 or pred.shape[0] != B: return d
        k = min(int(getattr(self, '_exec_blocks', None) or pred.shape[1]), pred.shape[1])
        with torch.no_grad():
            z = obs_embeddings['embed_1'][:, -1].to(pred.device, pred.dtype); e = ((z - pred[:, k - 1]) ** 2).mean(-1).float().cpu()
        le = torch.log(e + 1e-8); hist.extend(le.tolist())
        if os.environ.get('HJEPA_ADAPT_DEBUG'): print(f"metrics adapt dbg steps={steps_taken} k={k} pred={tuple(pred.shape)} exec={getattr(self, '_exec_blocks', None)} e={[round(x, 5) for x in e.tolist()]} n_hist={len(hist)}", flush=True)
        if len(hist) >= 10:
            lo, hi = torch.quantile(torch.tensor(hist), torch.tensor([1 / 3, 2 / 3]))
            d = torch.where(le > hi, torch.tensor(d_min), torch.where(le < lo, torch.tensor(d_max), torch.tensor(mid)))
            if down: d = d.clamp(max=mid)                                   # descend only: 2 by default, 1 under uncertainty, never 3
        if not count: return d
        for v in d.tolist(): self._adapt_counts[v] = self._adapt_counts.get(v, 0) + 1
        n = sum(self._adapt_counts.values())
        if n % 50 == 0: print(f"metrics adaptive lengths after {n} choices: {dict(sorted(self._adapt_counts.items()))}", flush=True)
        return d

    def _adaptive_length_up(self, obs_embeddings, d_min, d_max, steps_taken):
        """Looking-up planning rule (Nov 5): the top level's realised error decides the next segment length of the level below it.
        e = squared error between the top level's first predicted waypoint at the previous call and the top-level encoding of what is seen now.
        log e is ranked against every log e seen so far in this evaluation; top third -> d_min (the level below gets more waypoints through the
        stretch the top level could not predict), bottom third -> d_max, middle -> the middle length. Warm-up 10 samples; an episode's first call -> middle."""
        top = len(self.level_models); B = obs_embeddings['embed_1'].shape[0]; mid = (d_min + d_max) // 2
        hist = _ADAPT_HIST.setdefault('errors_up', []); counts = _ADAPT_HIST.setdefault('counts_up', {})
        prev = getattr(self, '_up_prev_subgoal', None); d = torch.full((B,), mid, dtype=torch.long)
        if prev is None or steps_taken == 0 or prev.shape[0] != B: return d
        with torch.no_grad():
            z = obs_embeddings[f'embed_{top}'][:, -1].to(prev.device, prev.dtype); e = ((z - prev) ** 2).mean(-1).float().cpu()
        le = torch.log(e + 1e-8); hist.extend(le.tolist())
        if len(hist) >= 10:
            lo, hi = torch.quantile(torch.tensor(hist), torch.tensor([1 / 3, 2 / 3]))
            d = torch.where(le > hi, torch.tensor(d_min), torch.where(le < lo, torch.tensor(d_max), torch.tensor(mid)))
        for v in d.tolist(): counts[v] = counts.get(v, 0) + 1
        n = sum(counts.values())
        if n % 50 == 0: print(f"metrics adaptive-up lengths after {n} choices: {dict(sorted(counts.items()))}", flush=True)
        return d

    def prediction_error_check(self, info_dict: dict, blocks_done: int):
        """Called by the policy after `blocks_done` blocks of the current commit were executed. Encodes the current observation at
        level 1 and compares it with the plan's prediction for that block. Returns a bool tensor (B,): True = replan this env now.
        Rule: the squared error e_b must stay below rho times the running mean of this episode's past block errors (EMA, decay 0.8);
        the first comparison of an episode only seeds the mean. rho = HJEPA_EARLYSTOP."""
        rho = float(os.environ.get('HJEPA_EARLYSTOP', '0') or 0)
        pred = getattr(self, '_l1_pred_blocks', None)
        if not rho or pred is None or blocks_done < 1 or blocks_done > pred.shape[1]: return None
        if os.environ.get('HJEPA_ES_DRYRUN'):                                                       # control: skip the encoder pass, never trigger
            return torch.zeros(pred.shape[0], dtype=torch.bool)
        with torch.no_grad():
            z = self._encode_all_levels(info_dict=info_dict, key='pixels')['embed_1'][:, -1]            # (B, D) what level 1 sees now
            e = ((z.to(pred.device, pred.dtype) - pred[:, blocks_done - 1]) ** 2).mean(-1)            # (B,)
        B = e.shape[0]
        ema = getattr(self, '_es_ema', None)
        if ema is None or ema.shape[0] != B: ema = torch.full((B,), float('nan'), device=e.device)
        fresh = torch.isnan(ema)
        trig = (~fresh) & (e > rho * ema)
        ema = torch.where(fresh, e, 0.8 * ema + 0.2 * e)
        self._es_ema = ema
        st = getattr(self, '_es_stats', {'checks': 0, 'triggers': 0}); st['checks'] += int(B); st['triggers'] += int(trig.sum()); self._es_stats = st
        if st['checks'] % 50 < B or bool(trig.any()): print(f"metrics earlystop: {st['triggers']} replans triggered in {st['checks']} block checks (last errors {[round(float(x), 4) for x in e[:4].tolist()]}, means {[round(float(x), 4) for x in ema[:4].tolist()]})", flush=True)
        return trig.cpu()

    def reset_prediction_error_state(self):
        self._es_ema = None

    def _wplog_flush(self):
        import torch as _t
        if getattr(self, '_wplog', None):
            os.makedirs(os.environ['HJEPA_WPLOG'], exist_ok=True); _t.save(self._wplog, os.path.join(os.environ['HJEPA_WPLOG'], f"{self._wplog_tag}.pt"))

    def _wplog_add(self, info_dict, obs_e, goal_e, wp_top, steps_taken, exec_blocks, n_actions):
        """Dec 5 (HJEPA_WPLOG=dir): per planning call, the real top-level and level-1 latents of the observation and the goal, the top level's first and
        last predicted waypoint, and every small numeric entry of the info dict (true state).  Reads only; one file per evaluation chunk."""
        import atexit
        import numpy as _np
        Lt = len(self.level_models); tag = os.environ.get('HJEPA_WPLOG_CHUNK', 'all')
        if getattr(self, '_wplog_tag', None) != tag:
            self._wplog_flush(); self._wplog_tag = tag; self._wplog = []
            if not getattr(self, '_wplog_reg', False): atexit.register(self._wplog_flush); self._wplog_reg = True
        f = lambda x: x.detach().float().cpu().clone()
        rec = {'steps_taken': int(steps_taken), 'o': f(obs_e[f'embed_{Lt}'][:, -1]), 'g': f(goal_e[f'embed_{Lt}'][:, -1]), 'o1': f(obs_e['embed_1'][:, -1]), 'g1': f(goal_e['embed_1'][:, -1]),
               'exec_blocks': exec_blocks, 'n_actions': n_actions}
        if wp_top is not None:
            lat = wp_top[0][:, 0] if wp_top[0].ndim == 4 else wp_top[0]
            rec.update(w1=f(lat[:, 1] if lat.shape[1] > 1 else lat[:, 0]), wend=f(lat[:, -1]), n_pred=int(lat.shape[1]), top_horizon=wp_top[1])
            if os.environ.get('HJEPA_WPLOG_ALL') == '1': rec['wall'] = f(lat)                # Dec 15 (exploitation gap, opt-in): every imagined top-level state of the chosen plan
        st = {}
        for k, v in info_dict.items():
            if 'pixel' in k or k == 'goal' or not (torch.is_tensor(v) or isinstance(v, _np.ndarray)): continue
            if isinstance(v, _np.ndarray) and v.dtype.kind not in 'fiub': continue
            a = torch.as_tensor(v)
            if a.dtype != torch.bool and not a.dtype.is_floating_point and a.dtype not in (torch.int32, torch.int64): continue
            if a.numel() <= 512: st[k] = a.detach().float().cpu().clone()
        rec['info'] = st; self._wplog.append(rec)
        if len(self._wplog) % 20 == 0: self._wplog_flush()

    def _level_plan_config(self, level: int) -> Any:
        """Return planning config for a specific hierarchy level."""
        return getattr(self._config, f'level{level}')

    def _replanning_interval(self) -> int:
        """Return the environment-step interval between solver calls (for the horizon schedules). With variable-length
        execution the policy's receding horizon is only an upper bound, so the schedule keeps the paper's interval."""
        receding = getattr(self._config, 'schedule_receding_horizon', None) or self._config.receding_horizon
        return int(receding) * int(self._level_plan_config(1).action_block)

    def _pre_decay_horizon(self, level: int, *, fallback: int) -> int:
        level_cfg = self._level_plan_config(level)
        configured = getattr(level_cfg, 'pre_decay_horizon', None)
        if configured is None:
            configured = getattr(self.level_models[level], 'temporal_stride', fallback)

        horizon = int(configured)
        if horizon <= 0:
            raise ValueError(
                f'pre_decay_horizon must be positive for level {level}, got {horizon}.'
            )
        return horizon

    def _horizon_schedules(
        self,
        *,
        eval_budget: int,
    ) -> dict[int, list[int]]:
        """Build recursive per-level horizon schedules for one evaluation."""
        calls = num_planning_calls(
            eval_budget=int(eval_budget),
            replanning_interval=self._replanning_interval(),
        )
        schedules: dict[int, list[int]] = {}
        highest_level = len(self.level_models)

        for level in range(highest_level, 0, -1):
            level_cfg = self._level_plan_config(level)
            horizon = level_cfg.horizon
            if level == highest_level and getattr(self._config, 'top_constant_horizon', False):   # Dec 10: no decay at the top level
                schedules[level] = [int(horizon)] * calls
                continue
            if level == highest_level:
                schedules[level] = decreasing_horizon_schedule(
                    num_calls=calls,
                    configured_horizon=horizon,
                )
                continue

            upper_schedule = schedules[level + 1]
            pre_decay_horizon = self._pre_decay_horizon(level, fallback=horizon)
            try:
                tail_start = upper_schedule.index(1)
            except ValueError:
                schedules[level] = [pre_decay_horizon] * calls
                continue

            tail = decreasing_horizon_schedule(
                num_calls=calls - tail_start,
                configured_horizon=horizon,
            )
            schedules[level] = [pre_decay_horizon] * tail_start + tail

        return schedules

    def _encode_all_levels(
        self,
        info_dict: dict,
        key: str = 'pixels',
    ) -> dict[str, torch.Tensor]:
        """Encode one pixel-like stream through all hierarchy levels.

        Returns a dict with HJEPA-style keys: embed_1..embed_N.
        Actions are intentionally ignored.
        """
        encoded = self._level1_encode_info(info_dict, key)
        if encoded.get('pixels') is None:
            raise KeyError(f"Missing '{key}' key in info_dict for hierarchical planning.")

        goal_pixels = encoded['pixels']
        if not torch.is_tensor(goal_pixels):
            goal_pixels = torch.as_tensor(goal_pixels)

        model_device = next(self.level_models[0].parameters()).device
        goal_pixels = goal_pixels.to(model_device)

        # Match JEPA get_cost behavior if a sample axis is present.
        if goal_pixels.ndim >= 6:
            goal_pixels = goal_pixels[:, 0]

        encoded['pixels'] = goal_pixels
        for info_key, value in list(encoded.items()):
            if info_key == 'pixels':
                continue
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            value = value.to(model_device)
            if value.ndim >= 4:
                value = value[:, 0]
            encoded[info_key] = value

        outputs: dict[str, torch.Tensor] = {}

        # These observation/goal embeddings are fixed conditioning inputs for planning.
        # Detach them so repeated GD steps do not try to backprop through the same
        # encoder graph multiple times.
        with torch.no_grad():
            for level in range(1, len(self.level_models) + 1):
                jepa = self.level_models[level - 1]
                input_key = self._level_input_key(level)
                if input_key not in encoded:
                    raise KeyError(
                        f"Missing '{input_key}' for level {level} encoding."
                    )

                if level > 1:
                    encoded[input_key] = self._latest_context_window(
                        encoded[input_key],
                        jepa.temporal_window_size,
                    )

                level_out = jepa.encode(
                    encoded,
                    key=input_key,
                    chunk_temporal_inputs=level > 1,
                )

                if level == 1: level_out['embed_0'] = _l1_noise(level_out['embed_0'])          # M2 (Nov 2): HJEPA_L1_NOISE, off by default
                encoded[f'embed_{level}'] = level_out['embed_0']
                outputs[f'embed_{level}'] = level_out['embed_0'][:, -1:].detach()

        return outputs

    def _level1_encode_info(self, info_dict: dict, key: str) -> dict[str, Any]:
        if key == 'goal':
            encoded = {'pixels': info_dict.get('goal')}
            if 'goal_proprio' in info_dict:
                encoded['proprio'] = info_dict['goal_proprio']
        else:
            encoded = {'pixels': info_dict.get(key)}
            if 'proprio' in info_dict:
                encoded['proprio'] = info_dict['proprio']

        return encoded

    @staticmethod
    def _level_input_key(level: int) -> str:
        return 'pixels' if level == 1 else f'embed_{level - 1}'

    @staticmethod
    def _latest_context_window(x: torch.Tensor, window_size: int) -> torch.Tensor:
        if x.shape[1] >= window_size:
            return x[:, -window_size:]

        prefix = x[:, :1].expand(-1, window_size - x.shape[1], *x.shape[2:])
        return torch.cat([prefix, x], dim=1)


class LevelCostModel(nn.Module):
    """Cost model for one level: rolls out in the level's own latent space and scores the
    predictions against the goal in the goal's latent space.

    ``get_cost`` runs three stages:
      1. roll out this level's predictor from ``embed_0`` with the candidate actions;
      2. if the goal lives at a higher level, encode the predicted latents (and, for the
         action cost, the candidate actions) up to that level with the upper JEPA encoders.
         The goal is usually the next waypoint of the level above, compared at that level's
         stride. When every level in between was skipped at horizon 1 with
         ``horizon_one_goal_cost_space='upper'``, the goal is the real goal at the highest
         skipped level, and the predictions are encoded up the chain at stride 1 ("dense"), so
         every predicted step is scored;
      3. compare with ``goal_embed_0`` (``JEPA.criterion``), plus the weighted action cost.
    """

    def __init__(
        self,
        model: Any,
        upper_models: list[Any],
    ) -> None:
        super().__init__()
        self.model = model
        self.upper_models = upper_models
        self.level = self.model.level

    def rollout(self, info_dict: dict, action_candidates: torch.Tensor) -> dict:
        return self.model.rollout(info_dict, action_candidates)

    def get_latent_action_queue(self) -> torch.Tensor | None:
        """Forward latent-action queue access to the wrapped level model."""
        if getattr(self.model, "skill_prior_start", False):                                           # Dec 22 Skill-JEPA baseline (skillvae.py): the planner's start statistics are those of the prior N(0, I); the clip box keeps the stored posterior means
            import sys, skillvae
            if sys._getframe(1).f_code.co_name == "_get_action_prior_stats": return skillvae.prior_set(self)
        _qo = os.environ.get("QUEUE_OVERRIDE")                                                         # Dec 6: replace the top level's stored codes (save_len2_queue.py): the
        if _qo and self.level == int(os.environ.get("QUEUE_OVERRIDE_LEVEL", 2)):                        # planner's start and clip box then come from length-2 codes only
            if not hasattr(self, "_qo"):
                self._qo = torch.load(_qo, map_location="cpu", weights_only=False)["codes"].float(); print(f"queue override: level {self.level} {tuple(self._qo.shape)} from {_qo}", flush=True)
            q = self.model.get_latent_action_queue()
            _parts = os.environ.get("QUEUE_OVERRIDE_PARTS")                                            # Dec 7: swap only some of the planner's stored-set statistics (mean, std, box);
            if _parts and torch.is_tensor(q) and q.numel() > 0:                                        # unset = all three = the Dec 6 behaviour below, unchanged
                return self._queue_override_parts(q, _parts)
            return self._qo.to(q.device if torch.is_tensor(q) else "cpu")
        return self.model.get_latent_action_queue()

    def _queue_override_parts(self, q: torch.Tensor, parts: str) -> torch.Tensor:
        """QUEUE_OVERRIDE_PARTS = list out of mean, std, box (separated by ',', '+' or blanks).  The planner (stable_worldmodel/solver/gd.py) reads the stored set
        twice: _get_action_prior_stats takes mean and std (start point and start-noise size), _get_action_clip_bounds takes the 2% / 98% quantiles (clip box).
        Named parts come from the override file, the others stay the model's own.  For the first caller the own queue is moved and rescaled per dimension so that
        its mean and std are exactly the wanted ones; for the second the queue whose quantiles are wanted is returned whole; any other caller gets the own queue."""
        import re, sys
        want = {x for x in re.split(r"[,+\s]+", parts.strip().lower()) if x}; bad = want - {"mean", "std", "box"}
        assert want and not bad, f"QUEUE_OVERRIDE_PARTS: unknown part(s) {sorted(bad)} in {parts!r}"
        own = q.detach().float(); ov = self._qo.to(own.device)
        if not hasattr(self, "_qo_parts"):
            st = lambda x: (x.mean(0), x.std(0, unbiased=False).clamp_min(1e-4), torch.quantile(x, 0.98, dim=0) - torch.quantile(x, 0.02, dim=0))
            (m0, s0, b0), (m1, s1, b1) = st(own), st(ov); mean = m1 if "mean" in want else m0; std = s1 if "std" in want else s0
            self._qo_parts = {"stats": (own - m0) / s0 * std + mean, "box": ov if "box" in want else own}
            m_, s_, _ = st(self._qo_parts["stats"]); b_ = st(self._qo_parts["box"])[2]; f = lambda v: "[" + " ".join(f"{float(x):.4f}" for x in v) + "]"
            print("wplog queue override parts: " + " ".join(f"{k}={'override' if k in want else 'own'}" for k in ("mean", "std", "box"))
                  + f" | mean used {f(m_)} own {f(m0)} override {f(m1)} | std used {f(s_)} own {f(s0)} override {f(s1)} | box width used {f(b_)} own {f(b0)} override {f(b1)}", flush=True)
        fr, caller = sys._getframe(2), None
        for _ in range(4):
            if fr is None: break
            if fr.f_code.co_name in ("_get_action_prior_stats", "_get_action_clip_bounds"): caller = fr.f_code.co_name; break
            fr = fr.f_back
        kind = {"_get_action_prior_stats": "stats", "_get_action_clip_bounds": "box"}.get(caller, "own")
        if kind not in self._qo_parts.setdefault("seen", set()):
            self._qo_parts["seen"].add(kind); print(f"wplog queue override parts caller: {caller} -> {kind}", flush=True)
        return q if kind == "own" else self._qo_parts[kind].to(q.device)

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        info_dict = self.rollout(info_dict, action_candidates)

        pred_emb = info_dict["predicted_embed_0"]
        use_upper_space = bool(info_dict.get('goal_embed_0_in_upper_space', True))
        goal_level = int(info_dict.get('goal_embed_0_level', self.level + 1))
        action_weight = float(info_dict.get("action_cost_weight", 0.0))
        steps = info_dict.get("subgoal_steps", None)
        if steps is not None and use_upper_space:
            # Variable-length segments: encode every predicted state up (stride 1) and keep the ones at the predicted
            # segment ends; a copy of the context state in front so that criterion's "drop the first" still applies.
            dense = self._project_to_goal_space(pred_emb, None, use_upper_space=True, dense=True, goal_level=goal_level)[0]
            B, S = dense.shape[:2]
            st = steps if torch.is_tensor(steps) else torch.as_tensor(steps)
            st = st.to(dense.device).long().clamp(max=dense.shape[2] - 1)
            if st.ndim == 3: st = st[:, 0]                                                             # (B, S, k) after the sample expansion
            if st.ndim == 1: st = st[None].expand(B, -1)                                              # (B, k)
            idx = st[:, None, :, None].expand(B, S, st.shape[-1], dense.shape[-1])
            pred_for_cost = torch.cat([dense[:, :, :1], torch.gather(dense, 2, idx)], dim=2)
            action_for_cost = None
        else:
            pred_for_cost, action_for_cost = self._project_to_goal_space(
                pred_emb,
                action_candidates if action_weight != 0.0 else None,
                use_upper_space=use_upper_space,
                dense=bool(info_dict.get("dense_upper_goal_projection", False)),
                goal_level=goal_level,
            )

        cost_info = dict(info_dict)
        cost_info["predicted_embed_0"] = pred_for_cost
        cost = self.model.criterion(cost_info)
        if action_weight != 0.0:
            action_cost = self._action_cost(action_for_cost, cost_info)
            if action_cost is not None:
                cost = cost + action_weight * action_cost
        _oc = info_dict.get("predicted_offchart_0")                                                    # Nov 25: off-chart cost (see JEPA.rollout), weight OFFCHART_W
        if _oc is not None:
            _w = float(os.environ.get("OFFCHART_W", 0)); _o = _oc.sum(-1).to(cost.dtype)
            if not getattr(self, "_oc_said", False):
                self._oc_said = True; print(f"off-chart cost: level {self.level} weight {_w} | goal cost mean {float(cost.mean()):.4f} | off-chart mean {float(_o.mean()):.4f} | shapes {tuple(cost.shape)} {tuple(_o.shape)}", flush=True)
            cost = cost + _w * _o.reshape(cost.shape)
        _sp = info_dict.get("predicted_prior_0")                                                       # Nov 29: skill-prior cost (see JEPA.rollout), weight SKILLPRIOR_W
        if _sp is not None:
            _w = float(os.environ.get("SKILLPRIOR_W", 0)); _o = _sp.sum(-1).to(cost.dtype)
            if not getattr(self, "_sp_said", False):
                self._sp_said = True; print(f"skill prior cost: level {self.level} weight {_w} | goal cost mean {float(cost.mean()):.4f} | prior cost mean {float(_o.mean()):.4f} | shapes {tuple(cost.shape)} {tuple(_o.shape)}", flush=True)
            cost = cost + _w * _o.reshape(cost.shape)
        _ac = info_dict.get("predicted_acid_0")                                                        # Dec 22: ACID baseline (acid.py): c_g + lambda * sigma_g / sigma_a * c_a, spreads over this call's candidates
        if _ac is not None and self.level == int(os.environ.get("ACID_LEVEL", 2)):
            import acid as _acid; cost = _acid.augment(self, cost, _ac)
        _pcp = os.environ.get("POSCOST")                                                                # Dec 5: position cost (fit_posprobe.py): a goal distance that keeps measuring at range
        if _pcp and float(os.environ.get("POSCOST_W", 0)) != 0 and self.level == int(os.environ.get("POSCOST_LEVEL", 2)):
            if not hasattr(self, "_pc"):
                _d = torch.load(_pcp, map_location="cpu", weights_only=False); self._pc = {k: torch.as_tensor(_d[k]).float() for k in ("W", "mu", "sd")}
            _P = {k: v.to(cost.device) for k, v in self._pc.items()}
            _pos = lambda h: torch.cat([(h.float() - _P["mu"]) / _P["sd"], torch.ones(*h.shape[:-1], 1, device=h.device)], -1) @ _P["W"]
            _end, _st = pred_for_cost[:, :, -1], pred_for_cost[:, :, 0]                                 # (B, S, D): plan end, start state (history 1)
            _g = cost_info["goal_embed_0"][..., -1, :].float()                                          # (B, 1, D)
            _pg = _pos(_g); _pcost = ((_pos(_end) - _pg) ** 2).sum(-1)                                   # (B, S) squared read-out distance of the plan end to the goal
            with torch.no_grad():                                                                       # scale so that at the start the position term equals the state-space term
                _lat0 = ((_st.float() - _g) ** 2).sum(-1); _pos0 = ((_pos(_st) - _pg) ** 2).sum(-1).clamp_min(1e-9)
            _w = float(os.environ["POSCOST_W"])
            if not getattr(self, "_pc_said", False):
                self._pc_said = True; print(f"position cost: level {self.level} weight {_w} | goal cost mean {float(cost.mean()):.4f} | start-goal read-out distance {float(_pos0.sqrt().mean()):.3f} | position term mean {float((_lat0 / _pos0 * _pcost).mean()):.4f} | shapes {tuple(cost.shape)} {tuple(_pcost.shape)}", flush=True)
            cost = cost + _w * (_lat0 / _pos0 * _pcost).reshape(cost.shape)
        _dcp = os.environ.get("DISTCOST")                                                               # DISTCOST hook (baselines/distance, Dec 11): learned goal distance
        if _dcp and float(os.environ.get("DISTCOST_W", 0)) != 0 and self.level == int(os.environ.get("DISTCOST_LEVEL", 2)):   # (CRL / QRL / HILP head on frozen level-2 latents)
            if not hasattr(self, "_dc"):
                import importlib.util as _ilu
                _lib = os.environ.get("DISTCOST_LIB", "/scratch/js16012/burst_dist/code/heads.py"); _sp = _ilu.spec_from_file_location("_distheads", _lib)
                _m = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_m)
                self._dc, _ck = _m.load_head(_dcp, kind=os.environ.get("DISTCOST_KIND") or None)
                print(f"distance head: {_ck['kind']} from {_dcp} | encoder hash {_ck['enc_hash']} | lib {_lib}", flush=True)
            self._dc.to(cost.device); _pw = float(os.environ.get("DISTCOST_POW", 2))
            _end, _st = pred_for_cost[:, :, -1].float(), pred_for_cost[:, :, 0].float()                    # (B, S, D): plan end, start state (history 1)
            _g = cost_info["goal_embed_0"][..., -1, :].float()                                          # (B, 1, D)
            _dcost = self._dc.distance(_end, _g.expand_as(_end)) ** _pw                                 # (B, S) learned distance of the plan end to the goal
            with torch.no_grad():                                                                       # scale so that at the start the head term equals the state-space term
                _lat0 = ((_st - _g) ** 2).sum(-1); _d0 = (self._dc.distance(_st, _g.expand_as(_st)) ** _pw).clamp_min(1e-9)
            _w = float(os.environ["DISTCOST_W"]); _term = (_lat0 / _d0 * _dcost).reshape(cost.shape)
            if not getattr(self, "_dc_said", False):
                self._dc_said = True; print(f"distance cost: level {self.level} weight {_w} pow {_pw} only {os.environ.get('DISTCOST_ONLY', '0')} | goal cost mean {float(cost.mean()):.4f} | start-goal head distance {float(_d0.mean() ** (1 / _pw)):.3f} | head term mean {float(_term.mean()):.4f} | shapes {tuple(cost.shape)} {tuple(_dcost.shape)}", flush=True)
            cost = _w * _term if os.environ.get("DISTCOST_ONLY") == "1" else cost + _w * _term
        _mcp = os.environ.get("MANCOST")                                                                # Dec 6: keep imagined states near real states (dump_manpool.py): relu(nearest real state / nn0 - ref)^2, scaled by the start cost
        if _mcp and float(os.environ.get("MANCOST_W", 0)) != 0 and self.level == int(os.environ.get("MANCOST_LEVEL", 2)):
            if not hasattr(self, "_mc"):
                _d = torch.load(_mcp, map_location="cpu", weights_only=False); self._mc = (torch.as_tensor(_d["pool"]).float(), float(_d["nn0"]), float(_d["ref"]))
            _pool, _nn0, _ref = self._mc; _pool = _pool.to(cost.device); _z = pred_for_cost[:, :, 1:].float(); _st = pred_for_cost[:, :, 0].float(); _g = cost_info["goal_embed_0"][..., -1, :].float()
            _om = torch.cdist(_z.reshape(-1, _z.shape[-1]), _pool).min(1).values.view(_z.shape[:-1]) / _nn0          # (B, S, K)
            _pen = (torch.relu(_om - _ref) ** 2).mean(-1) / _ref ** 2
            with torch.no_grad(): _lat0 = ((_st - _g) ** 2).sum(-1)
            _w = float(os.environ["MANCOST_W"])
            if not getattr(self, "_mc_said", False):
                self._mc_said = True; print(f"wplog manifold cost: level {self.level} weight {_w} ref {_ref:.2f} | goal cost mean {float(cost.mean()):.4f} | start cost {float(_lat0.mean()):.4f} | off-manifold mean {float(_om.mean()):.2f} | term mean {float((_lat0 * _pen).mean()):.4f} | shapes {tuple(cost.shape)} {tuple(_om.shape)}", flush=True)
            cost = cost + _w * (_lat0 * _pen).reshape(cost.shape)
        return cost

    def _project_to_goal_space(
        self,
        pred_emb: torch.Tensor,
        action_candidates: torch.Tensor | None,
        *,
        use_upper_space: bool,
        dense: bool,
        goal_level: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode predicted latents (and candidate actions) up to the goal's level."""
        if not self.upper_models or not use_upper_space:
            return pred_emb, None

        # Front-pad the predicted stream so that every window of the upper encoder is full.
        # Real-stride projection uses causal windows: pad window_size - 1. Dense (stride-1)
        # projection slides full windows over the stream: pad only when the stream is
        # shorter than one window. Actions get the same front pad, with zeros. With
        # window_size 1 (all paper models) the pad is 0.
        window_size = self.upper_models[0].temporal_window_size
        pad = max(0, window_size - pred_emb.shape[-2]) if dense else window_size - 1
        states = self._prefix_repeat_first(pred_emb, pad)

        pred_for_cost = self._encode_states_up(states, dense=dense, goal_level=goal_level)
        action_for_cost = None
        if action_candidates is not None:
            action_for_cost = self._encode_actions_up(
                states, action_candidates, pad=pad, dense=dense
            )
        return pred_for_cost, action_for_cost

    def _encode_states_up(
        self,
        states: torch.Tensor,
        *,
        dense: bool,
        goal_level: int,
    ) -> torch.Tensor:
        """Encode the padded predicted stream with the level above, then chain up to goal_level."""
        # None: each upper encoder uses its own temporal_stride.
        temporal_stride = 1 if dense else None
        b, s = states.shape[:2]
        input_key = f'embed_{self.level}'
        if self.level == 1: states = _l1_noise(states)                                            # M2: noise on the predicted level-1 stream read by the levels above
        upper_out = self.upper_models[0].encode(
            {input_key: states.flatten(0, 1)},
            key=input_key,
            chunk_temporal_inputs=True,
            temporal_stride=temporal_stride,
        )
        for upper_level in range(self.level + 2, goal_level + 1):
            input_key = f'embed_{upper_level - 1}'
            upper_out = self.upper_models[upper_level - self.level - 1].encode(
                {input_key: upper_out['embed_0']},
                key=input_key,
                chunk_temporal_inputs=True,
                temporal_stride=temporal_stride,
            )
        return upper_out["embed_0"].unflatten(0, (b, s))

    def _encode_actions_up(
        self,
        states: torch.Tensor,
        action_candidates: torch.Tensor,
        *,
        pad: int,
        dense: bool,
    ) -> torch.Tensor:
        """Pool the candidate actions into the upper level's macro-actions."""
        upper_model = self.upper_models[0]
        b, s = states.shape[:2]
        # Embed, front-pad like the states, and pad the end to the state length so the
        # upper model chunks states and actions with the same windows.
        action_emb = self.model.action_conditioning(action_candidates)[0] if hasattr(self.model, "action_conditioning") else self.model.action_embed(action_candidates)
        action_emb = self._prefix_zeros(action_emb, pad)
        action_emb = self._pad_zeros_to_length(action_emb, states.shape[-2])
        input_key = f'embed_{self.level}'
        chunked = upper_model._chunk_temporal_info(
            {input_key: states.flatten(0, 1), "action": action_emb.flatten(0, 1)},
            key=input_key,
            stride=1 if dense else upper_model.temporal_stride,
            window_size=upper_model.temporal_window_size,
        )
        pooled = upper_model.action_encoder(chunked["action"], chunked["action_mask"])

        # The final pooled action points beyond the final encoded upper state.
        return pooled.unflatten(0, (b, s))[..., :-1, :]

    def _action_cost(
        self,
        pred_action: torch.Tensor | None,
        info_dict: dict,
    ) -> torch.Tensor | None:
        target_action = info_dict.get("goal_action")
        if pred_action is None or target_action is None:
            return None

        cost_last_n = max(1, int(info_dict.get("cost_last_n", 1)))
        cost_window = min(cost_last_n, pred_action.shape[-2], target_action.shape[-2])
        if os.environ.get('HJEPA_DBG_SHAPES'): print(f"DBG action_cost level={self.level} pred={tuple(pred_action.shape)} target={tuple(target_action.shape)} steps={info_dict.get('subgoal_steps', None) is not None} upper={info_dict.get('goal_embed_0_in_upper_space')}", flush=True)
        pred_action = pred_action[..., -cost_window:, :]
        target_action = target_action[..., -cost_window:, :].expand_as(pred_action)

        cost = F.mse_loss(
            pred_action,
            target_action.detach(),
            reduction="none",
        )
        return cost.sum(dim=tuple(range(2, cost.ndim)))

    @staticmethod
    def _prefix_repeat_first(x: torch.Tensor, count: int) -> torch.Tensor:
        if count <= 0:
            return x

        prefix_shape = (*x.shape[:-2], count, x.shape[-1])
        prefix = x[..., :1, :].expand(prefix_shape)
        return torch.cat([prefix, x], dim=-2)

    @staticmethod
    def _prefix_zeros(x: torch.Tensor, count: int) -> torch.Tensor:
        if count <= 0:
            return x

        prefix = x.new_zeros(*x.shape[:-2], count, x.shape[-1])
        return torch.cat([prefix, x], dim=-2)

    @staticmethod
    def _pad_zeros_to_length(x: torch.Tensor, target_len: int) -> torch.Tensor:
        pad_len = target_len - x.shape[-2]
        if pad_len == 0:
            return x

        suffix = x.new_zeros(*x.shape[:-2], pad_len, x.shape[-1])
        return torch.cat([x, suffix], dim=-2)


def _select_runs_by_cost(runs):
    """runs: [(length, solver output)] for the same envs. Per env, keep the run whose chosen plan has the lowest predicted cost.
    Returns (merged output, picked lengths (B,))."""
    costs = torch.stack([r['best_cost'] for _, r in runs], 1)                                 # (B, n_lengths)
    pick = costs.argmin(1); B = costs.shape[0]; ar = torch.arange(B)
    def gather(vals):
        v0 = vals[0]
        if torch.is_tensor(v0) and v0.ndim >= 1 and v0.shape[0] == B and all(torch.is_tensor(v) and v.shape == v0.shape for v in vals):
            st = torch.stack([v.cpu() for v in vals], 1); return st[ar, pick].to(v0.device)
        return v0
    out = {k: gather([r[k] for _, r in runs]) for k in runs[0][1] if k != 'predictions'}
    out['predictions'] = {k: gather([r['predictions'][k] for _, r in runs]) for k in runs[0][1]['predictions']}
    lengths = torch.tensor([d for d, _ in runs])[pick]
    return out, lengths
