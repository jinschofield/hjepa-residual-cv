"""Make Push-T task files at other goal distances with exactly the procedure that made the existing goal_offset_75_val.pt.

Reads the reference file's task_info (dataset, sampler, seed, eval config), changes only eval.goal_offset_steps, and dumps with the
harness's own stratified sampler (planning_eval._sample_stratified_eval_starts). The H-JEPA goal_offset_75_val.pt predates task_info
(Oct 19), so when it is missing the eval config is rebuilt from the recipe that made it (H-JEPA README 4.2: `eval.py --config-name
pusht_flat policy=random load_eval_trajs_path=null eval.goal_offset_steps=75 eval.dataset_name=pusht_expert_val seed=42
dump_eval_trajs_path=...`), i.e. config/eval/pusht_flat.yaml with those overrides. With --check it first regenerates the reference
distance and asserts the same episodes and start steps, so the new files provably come from the same protocol (the check is what makes
the fallback safe).
The validation split (pusht_expert_val) is the source, as for the reference file; it is never used for training.
Usage: make_tasks.py <reference.pt> <out_dir> 25 50 [--check]"""
import os, sys, copy
R = os.environ.get("HJEPA_REPO", "/scratch/js16012/H-JEPA_official")
sys.path.insert(0, os.path.join(R, "h_jepa")); os.chdir(os.path.join(R, "h_jepa"))
import numpy as np
import torch
from omegaconf import OmegaConf
import planning_eval as pe

ref_path, out_dir = sys.argv[1], sys.argv[2]; check = "--check" in sys.argv
dists = [int(x) for x in sys.argv[3:] if x.isdigit()]
ref = torch.load(ref_path, map_location="cpu", weights_only=False)
info = ref.get("task_info") or {}
print("reference task_info:", {k: v for k, v in info.items() if k != "eval_config"}, flush=True)
if "eval_config" in info:
    base = OmegaConf.create(info["eval_config"])
else:
    if not check:
        sys.exit("reference file has no task_info.eval_config: the README-recipe fallback needs --check to prove it reproduces the reference")
    base = OmegaConf.load(os.path.join(R, "h_jepa", "config", "eval", "pusht_flat.yaml"))
    base.eval.dataset_name = "pusht_expert_val"; base.seed = 42; base.eval.goal_offset_steps = int(ref.get("goal_offset_steps", 75))
    print("no task_info in the reference: using the H-JEPA README recipe (pusht_flat, pusht_expert_val, seed 42); --check must confirm it", flush=True)
os.makedirs(out_dir, exist_ok=True)


def dump(d, path):
    cfg = copy.deepcopy(base)
    cfg.eval.goal_offset_steps = int(d); cfg.dump_eval_trajs_path = path; cfg.load_eval_trajs_path = None
    cfg.policy = "random"; cfg.cache_dir = os.environ.get("HJEPA_HOME", cfg.get("cache_dir"))
    cfg.eval.chunk_size = None                       # dump path; the random-policy rollout that follows the dump is irrelevant
    cfg.eval.eval_budget = max(int(cfg.eval.eval_budget), int(d))   # the World asserts max_episode_steps (2 x budget) >= goal offset
    pe.run_planning_eval(cfg, results_dir=os.path.join(out_dir, f"_dump_{d}"))
    return torch.load(path, map_location="cpu", weights_only=False)


if check:
    d0 = int(base.eval.goal_offset_steps); p = os.path.join(out_dir, f"_regen_{d0}.pt"); r2 = dump(d0, p)
    same_ep = np.array_equal(np.asarray(r2.get("episodes_idx")), np.asarray(ref.get("episodes_idx")))
    s1 = [int(np.asarray(e["step_idx"])[0]) for e in ref["data"]] if "step_idx" in ref["data"][0] else None
    s2 = [int(np.asarray(e["step_idx"])[0]) for e in r2["data"]] if "step_idx" in r2["data"][0] else None
    ss1, ss2 = ref.get("start_steps"), r2.get("start_steps")
    same_ss = ss1 is None or ss2 is None or np.array_equal(np.asarray(ss1), np.asarray(ss2))
    print(f"CHECK regenerate d={d0}: same episodes {same_ep}; same start steps {s1 == s2 if s1 is not None else 'n/a (no step_idx)'}; "
          f"same start_steps field {same_ss}", flush=True)
    assert same_ep and (s1 is None or s1 == s2) and same_ss, "regenerated reference differs: the sampler is not reproducible; stop"
for d in dists:
    p = os.path.join(out_dir, f"goal_offset_{d}_val.pt"); r = dump(d, p); print(f"wrote {p}: {len(r['data'])} tasks", flush=True)
