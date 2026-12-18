"""Evaluate an ID-WM planner with the H-JEPA harness (h_jepa/planning_eval.py, unchanged): same task files, same World, same per-step
success flag (the env's eval_state), same chunked/resumable runner. Only the policy builder is swapped:
  - native  (solver._target_ ends with IDWMSolver): SD-VAE pixel transform, action scaler from the training split, IDWMSolver;
  - latent  (solver._target_ ends with IDWMLatentHierarchicalSolver): the H-JEPA checkpoint in cfg.policy and its own transform and
    normaliser (the harness's hierarchical branch), the ablation solver.
The policy subclass hands the solver the raw (un-normalised) success of each env at every planning call, which the solver uses only at
ID-WM plan boundaries (stop once successful). HJEPA_TRACE_STATE=1 records the physical state trace, from which protocol_metrics.py
computes ID-WM's plan-boundary success next to the harness's per-step success.
Usage: eval_idwm.py <config.yaml> <results_dir> [dotlist overrides, e.g. eval.eval_budget=1875 load_eval_trajs_path=...]"""
import os, sys, json
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.environ.get("HJEPA_REPO", "/scratch/js16012/H-JEPA_official")
sys.path.insert(0, os.path.join(R, "h_jepa")); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "scripts"))
os.environ.setdefault("HJEPA_TRACE_STATE", "1")
sys.argv[1:3] = [os.path.abspath(a) for a in sys.argv[1:3]]; os.chdir(os.path.join(R, "h_jepa"))

import numpy as np
import torch
from omegaconf import OmegaConf
import stable_worldmodel as swm
import planning_eval as pe
from idwm.common import EvalPixelTransform, ActionScaler, SUCCESS_FNS, last_step

cfg_path, out_dir = sys.argv[1], sys.argv[2]
cfg = OmegaConf.merge(OmegaConf.load(cfg_path), OmegaConf.from_dotlist(sys.argv[3:]))
cfg.cache_dir = os.environ.get("HJEPA_HOME", cfg.get("cache_dir"))
target = str(cfg.solver._target_); kind = "latent" if target.endswith("IDWMLatentHierarchicalSolver") else "native"
env_key = str(cfg.solver.idwm.get("env", "pusht")); success_fn = SUCCESS_FNS.get(env_key)


class IDWMPolicy(swm.policy.WorldModelPolicy):
    def get_action(self, info_dict, **kw):
        if len(self._action_buffer) == 0 and success_fn is not None and "state" in info_dict and "goal_state" in info_dict:
            try:
                self.solver.raw_success = success_fn(last_step(info_dict["state"]), last_step(info_dict["goal_state"]))
            except Exception as e:                                   # never let the bookkeeping break an evaluation
                print(f"raw success unavailable: {e}", flush=True); self.solver.raw_success = None
        return super().get_action(info_dict, **kw)


if kind == "native":
    ll = torch.load(cfg.solver.idwm.ll_ckpt, map_location="cpu", weights_only=False)
    scaler = ActionScaler(ll["act_mean"].numpy(), ll["act_std"].numpy())
    pe._build_eval_process_from_policy_normalizer = lambda cfg, model=None: {"action": scaler}
    pe.img_transform = lambda cfg: EvalPixelTransform()


def _build_policy(cfg, process, transform, model=None):
    plan_cfg = pe._build_policy_plan_config(cfg)
    if kind == "native":
        from idwm.planner import IDWMSolver
        solver = IDWMSolver(idwm=OmegaConf.to_container(cfg.solver.idwm, resolve=True))
    else:
        from idwm.latent_solver import build_latent_solver
        model = pe.load_model(cfg, model); pe._drop_levels_above_model(cfg, model.num_levels)
        solver = build_latent_solver(cfg, model)
    return IDWMPolicy(solver=solver, config=plan_cfg, process=process, transform=transform, eval_budget=int(cfg.eval.eval_budget))


pe._build_policy = _build_policy
os.makedirs(out_dir, exist_ok=True)
print(f"ID-WM eval ({kind}): config {cfg_path}, tasks {cfg.load_eval_trajs_path}, budget {cfg.eval.eval_budget}, results {out_dir}", flush=True)
metrics = pe.run_planning_eval(cfg, results_dir=out_dir)
if metrics is not None:
    from protocol_metrics import summarise
    r = cfg.solver.idwm
    # env steps per fully executed plan: ID-WM H_hi x H_lo blocks; flat: the blocks executed per call (min(flat_horizon, receding_horizon))
    flat_exec = min(int(r.get("flat_horizon", 5)), int(cfg.plan_config.get("receding_horizon", r.get("flat_horizon", 5))))
    plan_len = (int(r.get("H_hi", 5)) * int(r.get("H_lo", 5)) if str(r.get("mode", "idwm")) == "idwm" else flat_exec) * int(cfg.plan_config.get("action_block", 5))
    s = summarise(out_dir, int(cfg.eval.eval_budget), plan_len, env_key)
    print("PROTOCOL", json.dumps({k: v for k, v in s.items() if not isinstance(v, list)}), flush=True)
