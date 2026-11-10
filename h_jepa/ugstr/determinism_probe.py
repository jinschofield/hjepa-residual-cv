"""UG-STR noise-floor probe (requested 2026-11-09): separate the three sources of run-to-run variation.
(1) restoration: reset the same task twice -> identical qpos/qvel/state?  (2) planner: the same observation planned twice with the
same generator seed -> identical first action block?  (3) dynamics: the same restored state stepped with the same fixed action
sequence twice -> identical trajectory?  Runs with and without HJEPA_DETERMINISTIC. Prints max abs differences."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa"); sys.path.insert(0, "/scratch/js16012/H-JEPA_official")
from omegaconf import OmegaConf
import stable_worldmodel as swm
import planning_eval as PE

def run(env, tasks, policy_ckpt, n_tasks=4, n_steps=20):
    cfg_name = "ant_l2_seg" if env == "ant" else "pusht_l2_seg"
    cfg = PE.load_eval_config(cfg_name) if hasattr(PE, "load_eval_config") else None
    raise SystemExit("fill in with the repo's config loader")  # placeholder replaced below

if __name__ == "__main__":
    print("probe placeholder")
