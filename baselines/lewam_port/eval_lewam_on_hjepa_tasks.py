"""Run a LeWAM checkpoint on OUR evaluation tasks, through OUR evaluation harness.

Why: LeWAM's own eval script draws (episode, start) pairs from a dataset by seed and uses stable-worldmodel 0.1.1.
Ours loads 50 fixed tasks from a .pt file and uses the copy of stable_worldmodel inside H-JEPA_official (its own
simulator versions and success rules). To compare on the same tasks, the LeWAM planner is plugged into our harness
as the policy. H-JEPA_official is only imported, never modified: two functions of h_jepa.planning_eval are replaced
in memory for this process.

Run with the H-JEPA interpreter (it already has stable_pretraining 0.1.7 and timm, which the LeWAM model code imports):
  cd /scratch/js16012/H-JEPA_official/h_jepa
  /scratch/js16012/envs/hjepa/bin/python /scratch/js16012/baselines/lewam_port/eval_lewam_on_hjepa_tasks.py \
      --eval-config pusht_flat --run-dir <folder with lewam_best.pt and lewam_config.json> --out <results folder>

What stays ours: the 50 tasks, the environment, the success rule, the step budget (eval.eval_budget).
What stays LeWAM's: the model, its image transform (the same ImageNet normalisation as ours), its action statistics,
and its planner settings (README defaults: gradient planner, 32 proposals, 5 Adam updates, trust region 0.01,
5 actions executed per replan).
"""
import argparse
import json
import os
import sys
from pathlib import Path

HJ = Path("/scratch/js16012/H-JEPA_official")
LEWAM = Path("/scratch/js16012/baselines/lewam")
os.environ["MUJOCO_GL"] = os.environ.get("HJEPA_MUJOCO_GL", "egl")      # as h_jepa/eval.py does
sys.path[:0] = [str(HJ / "h_jepa"), str(HJ), str(LEWAM), str(Path(__file__).resolve().parent)]

import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from torchvision.transforms import v2 as transforms  # noqa: E402

import planning_eval as pe  # noqa: E402  (ours)
from lewam.eval.planners import LeWAMPlanner  # noqa: E402  (theirs; BasePolicy resolves to our stable_worldmodel)
from lewam.eval.policy import LeWAMPolicy  # noqa: E402  (theirs; the reactive policy, used for GCBC)
from lewam.models.lewam import build_model  # noqa: E402
import lewam_ours  # noqa: E402,F401  (Dec 9: frames under 224 px are upsampled to 224 before the encoder, as in training)

IMAGENET = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def lewam_img_transform(img_size: int):
    """lewam.eval.episodes.img_transform, copied: that module imports dataset classes our stable_worldmodel lacks."""
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**IMAGENET),
        transforms.Resize(size=img_size),
    ])


class _OnOurTasks:
    """Mixin with the two changes our harness needs (see LeWAMOnOurTasks)."""

    base_seed = 42

    def set_env(self, env) -> None:
        super().set_env(env)
        chunk = os.environ.get("HJEPA_WPLOG_CHUNK", "tasks_000-000")
        start = int(chunk.split("_")[1].split("-")[0])
        self._flow_seed = self.base_seed + start
        self._flow_rng = None

    def get_action(self, info_dict: dict, **kwargs):
        info_dict = {k: v for k, v in info_dict.items() if k != "terminated"}
        return super().get_action(info_dict, **kwargs)


class PolicyOnOurTasks(_OnOurTasks, LeWAMPolicy):
    """Dec 9: LeWAM's reactive policy (no planning) with the same two changes; GCBC checkpoints run through it."""


class LeWAMOnOurTasks(LeWAMPlanner):
    """LeWAMPlanner with two changes that our harness needs.

    1. Our World steps every env at every step, so the planner must act in every env: the `terminated` flags are
       hidden from it (LeWAM's own World skips finished envs and the policy returns NaN actions for them).
    2. Our harness runs the tasks in chunks, each in a fresh World. The flow-noise generator is reseeded per chunk
       with base seed + first task index, so a task's result does not depend on which chunks ran before it
       (the rule our own planner seeds follow).
    """

    base_seed = 42

    def set_env(self, env) -> None:
        super().set_env(env)
        chunk = os.environ.get("HJEPA_WPLOG_CHUNK", "tasks_000-000")
        start = int(chunk.split("_")[1].split("-")[0])
        self._flow_seed = self.base_seed + start
        self._flow_rng = None

    def get_action(self, info_dict: dict, **kwargs):
        info_dict = {k: v for k, v in info_dict.items() if k != "terminated"}
        return super().get_action(info_dict, **kwargs)

    gaussian_proposals = False

    def _imagine_rollout(self, history, history_pad, z_goal, steps_to_goal, candidate_actions=None):
        """Dec 9 (--proposals gaussian): the policy is not used to propose plans. The initial population is N(0, 1)
        in LeWAM's z-scored action space (their own `plan_random_candidates` prior, which their code applies only to
        best-of-K), with the same population size, horizon and gradient refinement. The dynamics stay theirs."""
        if self.gaussian_proposals and candidate_actions is None:
            candidate_actions = torch.randn(history.shape[0], self.rollout_steps, self.frameskip, self.model.action_raw_dim,
                                            device=self.device, generator=self._flow_generator(self.device))
        return super()._imagine_rollout(history, history_pad, z_goal, steps_to_goal, candidate_actions=candidate_actions)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-config", required=True, help="one of h_jepa/config/eval, e.g. pusht_flat")
    ap.add_argument("--run-dir", required=True, help="folder with lewam_best.pt and lewam_config.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-eval", type=int, default=None)
    ap.add_argument("--eval-budget", type=int, default=None, help="default: our config's eval.eval_budget")
    ap.add_argument("--h0", type=float, default=None, help="goal horizon at the start in frameskip units; "
                    "default: our config's eval.goal_offset_steps / frameskip")
    ap.add_argument("--mode", default="plan", choices=["plan", "policy"],
                    help="plan = LeWAM's planner; policy = the reactive policy executing predicted chunks (GCBC)")
    ap.add_argument("--plan-mode", default="grad", choices=["grad", "best_of_k", "cem"])
    ap.add_argument("--num-proposals", type=int, default=32)
    ap.add_argument("--grad-steps", type=int, default=5)
    ap.add_argument("--grad-lr", type=float, default=0.05)
    ap.add_argument("--grad-tr", type=float, default=0.01, help="trust-region weight (theirs 0.01)")
    ap.add_argument("--proposals", default="policy", choices=["policy", "gaussian"],
                    help="policy = flow-policy samples (LeWAM); gaussian = N(0,1) plans, no policy (their broad-prior control)")
    ap.add_argument("--exec-actions", type=int, default=0, help="0 = frameskip")
    ap.add_argument("--weights", default="lewam_best.pt")
    ap.add_argument("overrides", nargs="*", help="extra hydra overrides for our eval config")
    args = ap.parse_args()

    overrides = [f"seed={args.seed}", *args.overrides]
    if args.num_eval is not None:
        overrides.append(f"eval.num_eval={args.num_eval}")
    if args.eval_budget is not None:
        overrides.append(f"eval.eval_budget={args.eval_budget}")
    with initialize_config_dir(config_dir=str(HJ / "h_jepa" / "config" / "eval"), version_base=None):
        cfg = compose(config_name=args.eval_config, overrides=overrides)
    run_dir = Path(args.run_dir)
    cfg.policy = f"lewam:{run_dir.name}"                    # a label only: nothing of ours is loaded from it

    model_cfg = json.loads((run_dir / "lewam_config.json").read_text())
    device = os.environ.get("HJEPA_DEVICE", "cuda")
    model = build_model(model_cfg)
    model.load_state_dict(torch.load(run_dir / args.weights, map_location="cpu"), strict=True)
    model = model.to(device).eval().requires_grad_(False)
    fs = int(model_cfg["fs"])
    assert int(model_cfg["img_size"]) == int(cfg.eval.img_size), \
        f"checkpoint is {model_cfg['img_size']}px, our tasks render at {cfg.eval.img_size}px"
    h0 = args.h0 if args.h0 is not None else float(cfg.eval.goal_offset_steps) / fs
    print(f"[adapter] eval config {args.eval_config}: tasks {cfg.load_eval_trajs_path}, budget {cfg.eval.eval_budget}, "
          f"num_eval {cfg.eval.num_eval}; LeWAM {run_dir} frameskip {fs} H_max {model_cfg.get('H_max')} h0 {h0} "
          f"mode {args.mode} plan_mode {args.plan_mode} proposals {args.proposals} K {args.num_proposals} grad_steps {args.grad_steps} lr {args.grad_lr} tr {args.grad_tr} exec {args.exec_actions or fs} device {device}", flush=True)

    transform = {"pixels": lewam_img_transform(int(cfg.eval.img_size)),
                 "goal": lewam_img_transform(int(cfg.eval.img_size))}

    lewam_model = model

    def build_lewam_policy(_cfg, _process, _transform, model=None):
        LeWAMOnOurTasks.base_seed = int(_cfg.seed)
        LeWAMOnOurTasks.gaussian_proposals = args.proposals == "gaussian"
        if args.mode == "policy":
            PolicyOnOurTasks.base_seed = int(_cfg.seed)
            return PolicyOnOurTasks(
                model=lewam_model, cfg=model_cfg, frameskip=fs, action_dim=int(model_cfg["action_raw_dim"]), h0=h0,
                transform=transform, flow_seed=int(_cfg.seed), num_exec_actions=args.exec_actions,
            )
        return LeWAMOnOurTasks(
            model=lewam_model, cfg=model_cfg, frameskip=fs, action_dim=int(model_cfg["action_raw_dim"]), h0=h0,
            transform=transform, flow_seed=int(_cfg.seed), plan_mode=args.plan_mode,
            num_proposals=args.num_proposals, exec_actions_per_plan=args.exec_actions,
            grad_steps=args.grad_steps, grad_lr=args.grad_lr, grad_clip=10.0, grad_tr=args.grad_tr, grad_action_clip=3.0,
            grad_all_k=True,
        )

    pe._build_policy = build_lewam_policy                                   # in memory only
    pe._build_eval_process_from_policy_normalizer = lambda _cfg, model=None: {}   # LeWAM un-z-scores its own actions
    metrics = pe.run_planning_eval(cfg, results_dir=args.out)
    if metrics is not None:
        print(f"[adapter] success_rate {metrics.get('success_rate')}", flush=True)
    print("ADAPTER_DONE", flush=True)


if __name__ == "__main__":
    main()
