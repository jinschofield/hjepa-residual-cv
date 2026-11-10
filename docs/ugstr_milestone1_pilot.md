# UG-STR milestone 1: counterfactual duration pilot — 2026-11-09 (Push-T complete; AntMaze running)

## Protocol (as run)
- Models: the existing level-2 arms on the frozen authors' level 1, uniform random 1–3 (`pusht_l2o_rand_uni`) and density
  β3 (`pusht_l2o_hd3_wh`); held durations via the `_fd1/_fd2/_fd3` twins (force_dur in the top level, trained lengths).
- Snapshots: 200 of 240 training windows (`pusht_train_snapshots_240.pt`, goal = state 75 steps on), never the validation
  tasks. Exact restoration through `_set_state` / `_set_goal_state`.
- Execution: 40 environment actions (4 planning calls at the shared 10-action cadence); same planner RNG stream per task.
- Settings: A = matched physical horizon (level-2 horizon 16/8/5 segments for d = 1/2/3, i.e. 80/80/75 actions);
  B = legacy (8 segments for every d: 40/80/120 actions).
- Outcome G_d: reduction of the environment's success distance (agent+block position, px) from start to the end of the
  budget; success within budget and the block-angle gap are recorded too.
- Planner seeds: 42 and 43 for every (task, d) (seed 44 queued for d = 2, 3). Everything is per-task paired.
- Cost: ~5 s per task for d = 2, 3 and ~50 s for d = 1 (one GPU); the held-1 runs needed continuation jobs.

## Result: the per-task preferred duration is not reproducible across planner seeds

| arm, setting | mean G_1 / G_2 / G_3 (seed-avg) | best fixed d | oracle − best fixed | seed-to-seed noise (median \|ΔG\|) | best-d agreement across seeds | decisive tasks |
|---|---|---|---|---|---|---|
| uniform, A | 78 / 151 / 152 | 3 | 52 | 88 | 39% | 3% |
| uniform, B | 105 / 148 / 110 | 2 | 46 | 108 | 31% | 2% |
| density β3, A | 129 / 142 / 138 | 2 | 68 | 95 | 44% | 4% |
| density β3, B | 143 / 147 / 126 | 2 | 79 | 70 | 47% | 20% |

Reading. The hindsight oracle beats the best fixed duration by 46–79 px, about 45% of the best fixed mean, which looks like
large headroom. But the same task with the same duration moves by 70–108 px when only the planner seed changes, and the
per-task best duration agrees between the two seeds 31–47% of the time, against 33% by chance. Tasks whose margin exceeds
twice the noise floor are 2–20% of the set, and even there the agreement is 0–53%. The "headroom" is planner noise
(gradient-based planning on Push-T is chaotic in the seed), not a property of the state and goal that a selector could learn.

What does survive is the mean level: held 1 is clearly worse for the uniform arm in both settings; held 3 is worse for the
density arm under the legacy horizon. These are global, not state-dependent, choices.

Go/no-go A (Push-T, 40-action horizon, this planner): **no-go** for learning a planning-time duration selector from this signal.
The brief's own criterion applies: variation in duration may help representation learning without a state-dependent choice.

Caveats and what would change the verdict. (i) A longer execution horizon might let systematic differences dominate the
noise; the cost is linear in the budget. (ii) A noise-reduced planner (more samples / deterministic kernels) would lower the
floor; `HJEPA_DETERMINISTIC` is now available and under test. (iii) Averaging more seeds per (task, d) reduces the noise in
the labels but not the question of whether the preference is stable; the two-seed agreement is the direct test and it is
at chance. (iv) Goal progress in pixels is the environment's own success metric but ignores the angle; the angle gain is
stored and can be reported.

## AntMaze (in progress)
- Snapshots: 200 tasks from the official generator on the training-split config, seed 7 (120 share a cell pair with an
  official task; positions differ). Restoration: settled pose at xy with a seeded settle; verified identical starts.
- Finding so far: with default kernels two runs of the same task and seed diverge from the first planning call to
  0.3–2.2 maze units after 40 actions (GPU float nondeterminism amplified by contact dynamics), as large as the mean progress
  any duration achieves in 40 actions. Seed-43 replicates, a 100-action budget and a deterministic-kernel rerun are queued.
- Numbers will be added when the seed pairs are complete.

## Files
- `h_jepa/ugstr/oracle_analysis.py` → `results/ugstr/oracle_summary.json`, figures `ugstr_oracle_headroom.png`,
  `ugstr_oracle_noise.png` (figures dir `JepaMagic/results/hjepa/figures/program`).
- Raw per-task traces: `results/ugstr/<env>/<arm>/<A|B>[/b100]/fd<d>/p<seed>/chunks/*.json`.
