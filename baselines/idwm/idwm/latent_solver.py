"""Ablation: the ID-WM planner in H-JEPA's frozen level-1 latent space (one representation for both planners).

High level: the same CDiT/DDPM generator, trained on the level-1 latent cache (vector tokens), Delta = 5 blocks = 25 env steps.
Low level: the frozen H-JEPA level-1 predictor (j1.predict / j1.action_embed, history 1, as in its own flat planner), CEM with the
ID-WM settings. Everything else (CEM over noise, cost, regulariser, execute-all-subgoals, plan-boundary stop) is the native planner's
_Base. Runs through the hierarchical branch of the H-JEPA harness (cfg.policy = an H-JEPA checkpoint)."""
import torch

from hierarchical_solver import HierarchicalSolver
from idwm.planner import _Base
from idwm.models import load_high


class _Rec:
    """Stand-in level solver so the harness's pop_solve_records / per-chunk reseeding see this solver's records and generator."""

    def __init__(self, parent):
        self._p = parent

    @property
    def solve_records(self): return self._p.solve_records

    @solve_records.setter
    def solve_records(self, v): self._p.solve_records = v

    @property
    def torch_gen(self): return self._p.torch_gen


class IDWMLatentHierarchicalSolver(_Base, HierarchicalSolver):
    def __init__(self, level_models, idwm):
        HierarchicalSolver.__init__(self, level_solvers={}, level_models=level_models)
        r = dict(idwm); dev = next(level_models[0].parameters()).device
        self._init_common(r, dev)
        self.high = load_high(r["hl_ckpt"], self.dev, int(r.get("ddim_steps", 25)))[0] if self.mode == "idwm" else None
        self.j1 = level_models[0]; self.box = None
        self.level_solvers = {1: _Rec(self)}

    def configure(self, *, action_space, n_envs, config):
        self._n_envs = self._n = int(n_envs); self._config = config
        ab = int(config.level1.action_block); per_env = int(torch.tensor(action_space.shape[1:]).prod())
        self._action_dim = per_env; self._A = per_env * ab; self._st = None

    def solve(self, info_dict, init_action=None, steps_taken=None, eval_budget=None):
        st = int(steps_taken or 0)
        with torch.no_grad():
            z = self._encode_all_levels(info_dict=info_dict, key="pixels")["embed_1"][:, -1].float()
            g = self._encode_all_levels(info_dict=info_dict, key="goal")["embed_1"][:, -1].float()
        B = z.shape[0]
        if st == 0 or self._st is None or self._st["B"] != B: self._reset(B, tuple(z.shape[1:]))
        j1 = self.j1

        def low_end(idx, zc, ha, X):
            b, N, T, A = X.shape
            ae = j1.action_embed(X.reshape(b * N, T, A)).float()
            ctx = zc[:, -1][:, None].expand(b, N, -1).reshape(b * N, 1, -1)
            for k in range(T):
                ctx = j1.predict(ctx[:, -1:], ae[:, k : k + 1])[:, -1:].float()
            return ctx[:, 0].reshape(b, N, -1)

        with torch.no_grad():
            return self._step(z[:, None], g, st, low_end, 0)


def build_latent_solver(cfg, model):
    from omegaconf import OmegaConf
    return IDWMLatentHierarchicalSolver(level_models=[model.get_level(1)], idwm=OmegaConf.to_container(cfg.solver.idwm, resolve=True))
