"""CPU smoke test, part B, for the LeWAM port (no real training, no GPU).

1. Forward pass of a freshly built LeWAM (the config the trainer wrote in part A) on frames read from OUR Push-T
   training file through LeWAM's own H5Frames reader.
2. Timed training steps at a small batch (CPU step time only).
3. Timed gradient planning (their LeWAMPlanner, 32 proposals, 5 Adam updates) at goal horizons of 25 and 75 steps.
4. Structure of OUR Push-T task file (the 50 evaluation tasks), for the adapter.

Usage: python smoke_extra.py <run_dir with lewam_config.json> <train h5> <task .pt>
"""
import json
import sys
import time

import numpy as np
import torch

run_dir, train_h5, task_pt = sys.argv[1], sys.argv[2], sys.argv[3]
torch.manual_seed(0)
torch.set_num_threads(4)

from importlib.metadata import version  # noqa: E402

print(f"[env] torch {torch.__version__} | stable-worldmodel {version('stable-worldmodel')} | "
      f"stable-pretraining {version('stable-pretraining')} | mujoco {version('mujoco')} | threads {torch.get_num_threads()}",
      flush=True)

try:
    from lewam.eval.planners import LeWAMPlanner  # noqa: E402  (needs stable_worldmodel.policy.BasePolicy)
    PLANNER_OK = True
except Exception as e:  # keep the other parts of the smoke test alive
    PLANNER_OK = False
    print(f"[plan] planner import FAILED: {type(e).__name__}: {e}", flush=True)
from lewam.models.lewam import build_model  # noqa: E402
from lewam.models.module import SIGReg  # noqa: E402
from lewam.train.datasets import H5Frames  # noqa: E402
from lewam.train.utils import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

cfg = json.loads(open(f"{run_dir}/lewam_config.json").read())
print("[cfg]", {k: cfg[k] for k in ("fs", "num_actions_pred", "num_states_pred", "history_len", "history_stride",
                                    "goal_type", "H_max", "z_dim", "action_raw_dim", "encoder_backbone",
                                    "state_head", "action_head") if k in cfg}, flush=True)
print("[data] action mean/std from OUR Push-T training file:", [round(x, 8) for x in cfg["action_mean"]], [round(x, 8) for x in cfg["action_std"]],
      "| released LeWAM Push-T checkpoint: [-0.00781257, 0.00686069] [0.20846748, 0.20674866]", flush=True)
model = build_model(cfg)
n_par = sum(p.numel() for p in model.parameters()) / 1e6
print(f"[model] {n_par:.2f}M parameters (paper: about 16.9M)", flush=True)

# 1. forward pass on our frames
frames = H5Frames(train_h5, "pixels")
idx = np.arange(0, 80, 5)                       # 16 frames of the first training episode
px = frames[idx].float() / 255.0
px = (px - IMAGENET_MEAN) / IMAGENET_STD
model.eval()
with torch.no_grad():
    z = model.encode(px)
print(f"[forward] frames {tuple(px.shape)} -> latents {tuple(z.shape)}, finite {bool(torch.isfinite(z).all())}", flush=True)

# 1b. cost of reading random frames straight from the compressed h5 (data.source=h5)
rng = np.random.default_rng(0)
ridx = np.sort(rng.integers(0, len(frames), 64))
t0 = time.time()
_ = frames[ridx]
dt = time.time() - t0
print(f"[data] 64 random frames from the compressed h5: {dt:.1f}s = {dt / 64 * 1000:.0f} ms per frame (one process)", flush=True)

# 2. timed training steps (loss as in scripts/train_lewam.py: action flow + state MSE + SIGReg)
B, hl, fs, C, A, D = 16, cfg["history_len"], cfg["fs"], cfg["num_actions_pred"], cfg["action_raw_dim"], cfg["z_dim"]
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
sigreg = SIGReg()
img = torch.randn(B, hl + 2, 3, 224, 224)       # history frames + one state target + one goal
times = []
for step in range(6):
    t0 = time.time()
    lat = model.encode(img.flatten(0, 1)).view(B, hl + 2, D)
    z_hist, z_next, z_goal = lat[:, :hl], lat[:, hl:hl + 1], lat[:, hl + 1]
    l_act, l_state = model.loss(z_hist, torch.zeros(B, hl, dtype=torch.bool), torch.randn(B, C, A), torch.ones(B, C),
                                z_next, torch.ones(B, 1), z_goal=z_goal, h_norm=torch.rand(B))
    l_reg = sigreg(lat.transpose(0, 1))
    loss = l_act + l_state + 0.04 * l_reg
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    times.append(time.time() - t0)
    print(f"[train] step {step} loss {loss.item():.4f} act {l_act.item():.4f} state {l_state.item():.4f} "
          f"reg {l_reg.item():.4f} {times[-1]:.2f}s", flush=True)
step_s = float(np.median(times[1:]))
print(f"[train] CPU, 4 threads: {step_s:.2f} s per step at batch {B} ({B * (hl + 2)} images) "
      f"= {step_s / (B * (hl + 2)) * 1000:.1f} ms per image", flush=True)

# 3. timed gradient planning on random latents (the cost does not depend on the weights)
model.eval().requires_grad_(False)
cfg_eval = {**cfg, "action_mean": cfg.get("action_mean", [0.0] * A), "action_std": cfg.get("action_std", [1.0] * A)}
for offset in ((25, 75) if PLANNER_OK else ()):
    planner = LeWAMPlanner(model, cfg_eval, frameskip=fs, action_dim=A, h0=offset / fs, plan_mode="grad",
                           num_proposals=32, grad_steps=5, grad_tr=0.01, grad_all_k=True, exec_actions_per_plan=5)
    for n_envs in (1, 5):
        hist = torch.randn(n_envs, hl, D)
        pad = torch.zeros(n_envs, hl, dtype=torch.bool)
        goal = torch.randn(n_envs, D)
        steps = torch.full((n_envs,), offset / fs)
        t0 = time.time()
        plan = planner._gradient_plan(hist, pad, goal, steps)
        dt = time.time() - t0
        print(f"[plan] goal offset {offset} steps, {n_envs} env(s): plan {tuple(plan.shape)} in {dt:.1f}s "
              f"({dt / n_envs:.1f}s per env per replan)", flush=True)

# 4. our task file
payload = torch.load(task_pt, map_location="cpu", weights_only=False)
print(f"[tasks] {task_pt}: type {type(payload).__name__}", flush=True)
if isinstance(payload, dict):
    for k, v in payload.items():
        if k == "data":
            print(f"[tasks] data: {type(v).__name__} of {len(v)} tasks", flush=True)
            first = v[0] if isinstance(v, (list, tuple)) else v
            if isinstance(first, dict):
                for kk, vv in first.items():
                    shape = tuple(vv.shape) if hasattr(vv, "shape") else (len(vv) if hasattr(vv, "__len__") else vv)
                    print(f"[tasks]   {kk}: {type(vv).__name__} {shape}", flush=True)
        else:
            desc = tuple(v.shape) if hasattr(v, "shape") else (v if not hasattr(v, "__len__") or isinstance(v, str) else f"len {len(v)}")
            print(f"[tasks] {k}: {type(v).__name__} {str(desc)[:200]}", flush=True)
print("SMOKE_B_DONE", flush=True)
