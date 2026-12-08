#!/usr/bin/env python
"""Dump OGBench Scene eval tasks: fixed-offset chunks of the dataset in which the scene changes.

Same output format as generate_dataset_eval_trajs.py (dataset_eval_trajs_v1): one chunk of
`goal_offset_steps` consecutive dataset rows per task; the evaluator starts from the first row
and takes the last row as the goal (state and image).

Cube centres its chunks on the grasp. Scene has no single grasp event, so a chunk is a
candidate when at least one object differs between its first and its last row by more than
OGBench's success tolerance:

  cube    the cube position moves by more than --min-cube-move (3-D distance, metres)
  drawer  the drawer slide changes by more than --min-drawer-change (metres)
  window  the window slide changes by more than --min-window-change (metres)
  button  a button state differs

The thresholds must stay above the success tolerances of the environment (0.04 m for the cube,
the drawer and the window), otherwise the start state already passes the success test. Each
selected task is checked with the environment: the start state must fail the success test for
the goal and the goal state must pass it. Tasks are taken in turn from the four kinds, and two
tasks of one episode do not overlap. A chunk can carry more than one label; the labels and the
size of every change are saved in task_info.

A change can be complete a few rows after the start (a button press that is already under way,
a cube that is already falling), and then the goal is reached with almost no control.
--min-first-success-step N rejects a chunk when a recorded row before row N already passes the
success test for the goal row, so the change is not complete before row N. The default 0
applies no such filter.
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# generation_provenance() runs `git status`; keep it from refreshing the index of the working copy.
os.environ.setdefault("GIT_OPTIONAL_LOCKS", "0")

import numpy as np
import torch
from omegaconf import OmegaConf

from planning_eval import generation_provenance, get_dataset, load_eval_config


KINDS = ("cube", "drawer", "window", "button")
SUCCESS_TOLERANCE = 0.04  # OGBench SceneEnv._compute_successes: cube, drawer and window


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config-name", default="scene_flat", help="Eval config name under config/eval.")
    parser.add_argument("--output-path", required=True, help="Where to write the .pt file.")
    parser.add_argument("--goal-offset-steps", type=int, default=None, help="Rows per chunk. Defaults to eval.goal_offset_steps.")
    parser.add_argument("--eval-budget", type=int, default=None, help="Stored in the file. Defaults to eval.eval_budget.")
    parser.add_argument("--num-episodes", type=int, default=None, help="Number of tasks. Defaults to eval.num_eval.")
    parser.add_argument("--seed", type=int, default=None, help="Defaults to the config seed.")
    parser.add_argument("--dataset-name", default=None, help="Defaults to eval.dataset_name.")
    parser.add_argument("--min-cube-move", type=float, default=0.06)
    parser.add_argument("--min-drawer-change", type=float, default=0.06)
    parser.add_argument("--min-window-change", type=float, default=0.06)
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS), help="Kinds to take tasks from, in turn.")
    parser.add_argument(
        "--min-first-success-step",
        type=int,
        default=0,
        help="Reject a chunk when a recorded row before this one already passes the success test for the goal row (0: off).",
    )
    return parser.parse_args()


def find_candidates(qpos, buttons, offsets, lengths, layout, goal_offset_steps, thresholds):
    """Every chunk (episode, start) whose last row is a real transition, with its changes and labels."""
    last = goal_offset_steps - 1
    block = qpos[:, layout["block_pos"]].astype(np.float64)
    drawer = qpos[:, layout["drawer"]].astype(np.float64)
    window = qpos[:, layout["window"]].astype(np.float64)
    buttons = np.rint(buttons).astype(np.int64)

    out = {key: [] for key in ("episode", "start", "cube", "drawer", "window", "button")}
    for episode, (offset, length) in enumerate(zip(offsets, lengths)):
        # The goal row is start + last. Keep it before the final row of the episode, whose
        # action has no next state.
        count = int(length) - 1 - last
        if count <= 0:
            continue
        a = slice(int(offset), int(offset) + count)
        b = slice(int(offset) + last, int(offset) + last + count)
        out["episode"].append(np.full(count, episode, dtype=np.int64))
        out["start"].append(np.arange(count, dtype=np.int64))
        out["cube"].append(np.linalg.norm(block[b] - block[a], axis=1))
        out["drawer"].append(np.abs(drawer[b] - drawer[a]))
        out["window"].append(np.abs(window[b] - window[a]))
        out["button"].append(np.any(buttons[b] != buttons[a], axis=1).astype(np.float64))
    if not out["episode"]:
        raise ValueError("No episode is long enough for the requested goal offset.")
    cands = {key: np.concatenate(value) for key, value in out.items()}
    cands["flags"] = {
        "cube": cands["cube"] > thresholds["cube"],
        "drawer": cands["drawer"] > thresholds["drawer"],
        "window": cands["window"] > thresholds["window"],
        "button": cands["button"] > 0.5,
    }
    return cands


def labels_of(cands, idx):
    return [kind for kind in KINDS if bool(cands["flags"][kind][idx])]


def select_tasks(cands, kinds, num_tasks, min_gap, rng, accept):
    """Take tasks from the kinds in turn; tasks of one episode start at least min_gap rows apart."""
    pools = {kind: rng.permutation(np.flatnonzero(cands["flags"][kind])) for kind in kinds}
    pointer = dict.fromkeys(kinds, 0)
    taken: dict[int, list[int]] = {}
    chosen, primary, checks = [], [], []
    rejected = Counter()
    while len(chosen) < num_tasks:
        progressed = False
        for kind in kinds:
            if len(chosen) >= num_tasks:
                break
            pool = pools[kind]
            while pointer[kind] < len(pool):
                idx = int(pool[pointer[kind]])
                pointer[kind] += 1
                episode, start = int(cands["episode"][idx]), int(cands["start"][idx])
                if any(abs(start - other) < min_gap for other in taken.get(episode, [])):
                    continue
                check = accept(episode, start)
                if not check["ok"]:
                    rejected[f"{kind}/{check['reason']}"] += 1
                    continue
                chosen.append(idx)
                primary.append(kind)
                checks.append(check)
                taken.setdefault(episode, []).append(start)
                progressed = True
                break
        if not progressed:
            break
    return chosen, primary, checks, rejected


def main() -> None:
    args = parse_args()
    cfg = load_eval_config(config_name=args.config_name)
    goal_offset_steps = int(args.goal_offset_steps or cfg.eval.goal_offset_steps)
    eval_budget = int(args.eval_budget or cfg.eval.eval_budget)
    num_tasks = int(args.num_episodes or cfg.eval.num_eval)
    seed = int(args.seed if args.seed is not None else cfg.seed)
    dataset_name = args.dataset_name or str(cfg.eval.dataset_name)
    thresholds = {
        "cube": float(args.min_cube_move),
        "drawer": float(args.min_drawer_change),
        "window": float(args.min_window_change),
    }
    for kind, value in thresholds.items():
        if value <= SUCCESS_TOLERANCE:
            raise ValueError(f"--min-{kind} threshold {value} must be above the success tolerance {SUCCESS_TOLERANCE}.")
    if goal_offset_steps < 2:
        raise ValueError("--goal-offset-steps must be at least 2.")

    from stable_worldmodel.envs.ogbench.scene_env import SceneEnv

    env = SceneEnv(ob_type="states")
    env.reset()
    layout = env.qpos_layout
    print(f"TASKS qpos layout {layout} | nq {env.model.nq} nv {env.model.nv}", flush=True)

    dataset = get_dataset(cfg, dataset_name)
    qpos = dataset.get_col_data("qpos")
    qvel = dataset.get_col_data("qvel")
    buttons = dataset.get_col_data("button_states")
    if qpos.shape[1] != env.model.nq or qvel.shape[1] != env.model.nv:
        raise ValueError(f"Dataset qpos/qvel {qpos.shape}/{qvel.shape} do not match the model ({env.model.nq}, {env.model.nv}).")

    cands = find_candidates(qpos, buttons, dataset.offsets, dataset.lengths, layout, goal_offset_steps, thresholds)
    total = int(cands["episode"].size)
    any_change = np.zeros(total, dtype=bool)
    for kind in KINDS:
        any_change |= cands["flags"][kind]
    candidate_counts = {kind: int(cands["flags"][kind].sum()) for kind in KINDS}
    print(
        f"TASKS dataset {dataset_name}: {len(dataset.lengths)} episodes, {total} chunks of {goal_offset_steps} rows "
        f"(goal = start + {goal_offset_steps - 1} steps); with a change: {int(any_change.sum())}; per kind: {candidate_counts}",
        flush=True,
    )

    min_first_success = int(args.min_first_success_step)
    if not 0 <= min_first_success < goal_offset_steps:
        raise ValueError("--min-first-success-step must be in [0, goal_offset_steps).")

    def first_recorded_success(row0: int) -> int:
        """First row of the chunk whose recorded state passes the success test for the goal row."""
        q = qpos[row0 : row0 + goal_offset_steps].astype(np.float64)
        b = np.rint(buttons[row0 : row0 + goal_offset_steps]).astype(np.int64)
        passes = (
            (np.linalg.norm(q[:, layout["block_pos"]] - q[-1, layout["block_pos"]], axis=1) <= SUCCESS_TOLERANCE)
            & (np.abs(q[:, layout["drawer"]] - q[-1, layout["drawer"]]) <= SUCCESS_TOLERANCE)
            & (np.abs(q[:, layout["window"]] - q[-1, layout["window"]]) <= SUCCESS_TOLERANCE)
            & np.all(b == b[-1], axis=1)
        )
        return int(np.argmax(passes))

    def accept(episode: int, start: int) -> dict:
        row0 = int(dataset.offsets[episode]) + start
        row1 = row0 + goal_offset_steps - 1
        first = first_recorded_success(row0)
        if first < min_first_success:
            return {"ok": False, "reason": "early", "first_recorded_success": first}
        env.set_state(qpos[row0], qvel[row0], buttons[row0])
        env.set_goal_state(qpos[row1], buttons[row1])
        at_start = env.goal_successes()
        env.set_state(qpos[row1], qvel[row1], buttons[row1])
        at_goal = env.goal_successes()
        return {
            "ok": (not all(at_start.values())) and all(at_goal.values()),
            "reason": "environment_check",
            "start_success": at_start,
            "goal_success": at_goal,
            "first_recorded_success": first,
        }

    rng = np.random.default_rng(seed)
    chosen, primary, checks, rejected = select_tasks(
        cands, list(args.kinds), num_tasks, goal_offset_steps, rng, accept
    )
    if len(chosen) < num_tasks:
        raise ValueError(
            f"Only {len(chosen)} of {num_tasks} tasks found (candidates per kind {candidate_counts}, rejected {dict(rejected)})."
        )

    episodes_idx = [int(cands["episode"][i]) for i in chosen]
    start_steps = [int(cands["start"][i]) for i in chosen]
    labels = [labels_of(cands, i) for i in chosen]
    changes = {key: [float(cands[key][i]) for i in chosen] for key in ("cube", "drawer", "window", "button")}

    data = []
    for episode, start in zip(episodes_idx, start_steps):
        chunk = dataset.load_chunk(
            np.asarray([episode], dtype=np.int64),
            np.asarray([start], dtype=np.int64),
            np.asarray([start + goal_offset_steps], dtype=np.int64),
        )[0]
        data.append(chunk)

    counts_primary = dict(Counter(primary))
    counts_label = {kind: int(sum(kind in task for task in labels)) for kind in KINDS}
    counts_combination = dict(Counter("+".join(task) for task in labels))

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "dataset_eval_trajs_v1",
        "data": data,
        "columns": list(dataset.column_names),
        "episodes_idx": episodes_idx,
        "start_steps": start_steps,
        "goal_offset_steps": int(goal_offset_steps),
        "eval_budget": int(eval_budget),
        "process": {},
        "task_info": {
            "dataset_name": dataset_name,
            "world_config_path": str(cfg.get("world_config_path", "")),
            "world": OmegaConf.to_container(cfg.get("world", {}), resolve=True),
            "sampling_mode": "scene_change",
            "filters": [],
            "seed": int(seed),
            "num_episodes": int(num_tasks),
            "candidate_count": int(any_change.sum()),
            "candidate_counts": candidate_counts,
            "rejected": dict(rejected),
            "thresholds": thresholds,
            "success_tolerance": SUCCESS_TOLERANCE,
            "goal_row": int(goal_offset_steps - 1),
            "kinds_requested": list(args.kinds),
            "primary_kind": primary,
            "labels": labels,
            "changes": changes,
            "start_success": [check["start_success"] for check in checks],
            "goal_success": [check["goal_success"] for check in checks],
            "min_first_success_step": min_first_success,
            "first_recorded_success": [check["first_recorded_success"] for check in checks],
            "counts_primary": counts_primary,
            "counts_label": counts_label,
            "counts_combination": counts_combination,
            **generation_provenance(),
        },
    }
    torch.save(payload, output_path)

    print(f"TASKS saved {len(data)} tasks to {output_path} (goal_offset_steps {goal_offset_steps}, eval_budget {eval_budget}, seed {seed})")
    print(f"TASKS thresholds {thresholds} | success tolerance {SUCCESS_TOLERANCE}")
    print(f"TASKS kind a task was picked for: {counts_primary}")
    print(f"TASKS tasks carrying each label: {counts_label}")
    print(f"TASKS label combinations: {counts_combination}")
    print(f"TASKS distinct episodes {len(set(episodes_idx))} | rejected candidates (kind/reason) {dict(rejected)}")
    first = np.asarray([check["first_recorded_success"] for check in checks])
    print(
        f"TASKS first recorded row that passes the goal test: min {first.min()} median {np.median(first):.0f} max {first.max()} "
        f"(goal row {goal_offset_steps - 1}; --min-first-success-step {min_first_success}) | tasks below half the chunk: {int((first < goal_offset_steps // 2).sum())}"
    )
    for key in ("cube", "drawer", "window"):
        values = np.asarray(changes[key])
        print(f"TASKS change in {key}: min {values.min():.3f} median {np.median(values):.3f} max {values.max():.3f}")
    sizes = {col: tuple(value.shape) for col, value in data[0].items() if hasattr(value, "shape")}
    print(f"TASKS columns of one chunk: {sizes}")


if __name__ == "__main__":
    main()
