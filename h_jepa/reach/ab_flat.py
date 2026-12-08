"""Offline A/B of one planning call (Nov 21): the released flat planner's solve (GradientSolver on the raw level-1 JEPA, goal pixels encoded
inside JEPA.get_cost, planning horizon from get_planning_horizon) against the reach wrapper's flat path (same solver object, goal pre-encoded
as goal_embed_0, planning_horizon fixed). Reports the predicted best cost, the horizon used, the returned action shapes and the first
actions of each, and the cost each path assigns to the other's plan. Usage: ab_flat.py <env> <ckpt> <dump.pt> [--samples 800 --lr 0.05 --horizon 15]"""
import sys, os, argparse, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gymnasium as gym
from stable_worldmodel.solver import GradientSolver
from stable_worldmodel.solver.solver import get_planning_horizon
import stable_worldmodel as swm
ap = argparse.ArgumentParser(); ap.add_argument("env"); ap.add_argument("ckpt"); ap.add_argument("dump"); ap.add_argument("--samples", type=int, default=800); ap.add_argument("--lr", type=float, default=0.05); ap.add_argument("--horizon", type=int, default=15)
a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
m = torch.load(a.ckpt, map_location="cpu", weights_only=False).to(dev).eval(); j1 = m.get_level(1)
d = torch.load(a.dump, map_location="cpu", weights_only=False); info = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d["info_dict"].items()}
B = info["pixels"].shape[0]; A_env = 2 if a.env == "pusht" else 8
print("dump keys:", {k: (tuple(v.shape) if torch.is_tensor(v) else v) for k, v in info.items()}); print("plan config:", d["plan_config"]); print("steps_taken", d["steps_taken"], "eval_budget", d["eval_budget"])
space = gym.spaces.Box(low=-np.ones((B, A_env), np.float32), high=np.ones((B, A_env), np.float32))
def make():
    s = GradientSolver(model=j1, n_steps=90, batch_size=1, var_scale=1.0, num_samples=a.samples, action_noise=0, device=dev, seed=42, optimizer_cls=torch.optim.AdamW, optimizer_kwargs={"lr": a.lr})
    s.configure(action_space=space, n_envs=B, config=d["plan_config"], level=1); return s
torch.manual_seed(0)
# (a) released flat path: goal pixels in the info dict, horizon from the schedule
sa = make(); ia = dict(info); ia.pop("goal_embed_0", None)
ha = get_planning_horizon(configured_horizon=sa.horizon, replanning_interval=int(d["plan_config"].receding_horizon) * int(d["plan_config"].action_block), steps_taken=d["steps_taken"], eval_budget=d["eval_budget"])
with torch.enable_grad(): ra = sa.solve(info_dict=ia, planning_horizon=a.horizon, steps_taken=d["steps_taken"], eval_budget=d["eval_budget"])   # same horizon as the wrapper; only the goal handling differs
# (b) the wrapper's flat path: the goal encoded exactly as ReachHierarchicalSolver.solve does (HierarchicalSolver._encode_all_levels), fixed horizon
from hierarchical_solver import HierarchicalSolver
hs = HierarchicalSolver(level_solvers={}, level_models=[j1])
with torch.no_grad(): genc = hs._encode_all_levels(info_dict=dict(info), key="goal")["embed_1"][:, -1]
sb = make(); ib = dict(info); ib["goal_embed_0"] = genc[:, None]
with torch.enable_grad(): rb = sb.solve(info_dict=ib, planning_horizon=a.horizon, steps_taken=d["steps_taken"], eval_budget=d["eval_budget"])
print(f"cost_last_n used: {sa._config.cost_last_n}; schedule horizon would be {ha}"); print(f"(a) released path (goal pixels encoded in get_cost): horizon {a.horizon}, actions {tuple(ra['actions'].shape)}, best_cost {ra['best_cost'].tolist()}")
print(f"(b) wrapper path:  horizon {a.horizon}, actions {tuple(rb['actions'].shape)}, best_cost {rb['best_cost'].tolist()}")
print("goal_embed_0 shape used by (b):", tuple(ib["goal_embed_0"].shape), "| first action (a):", ra["actions"][0, 0, :4].tolist(), "| (b):", rb["actions"][0, 0, :4].tolist())
# cross-evaluate: cost of each plan under the other path's info (same model, same criterion)
with torch.no_grad():
    for name, acts, inf in (("plan a under b-info", ra["actions"], ib), ("plan b under a-info", rb["actions"], ia)):
        try:
            T = acts.shape[1]; x = acts.to(dev)[:, None]                                      # (B, 1, T, A)
            c = j1.get_cost(dict(inf, cost_last_n=int(d["plan_config"].cost_last_n)), x); print(name, "cost", c.reshape(-1).tolist())
        except Exception as e: print(name, "failed:", repr(e))
