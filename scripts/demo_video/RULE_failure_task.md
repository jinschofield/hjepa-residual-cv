# Rule for the slide 1 demo task (written 9 Dec 2026, before the sweep results)

Data:
1. Plain (`l2o_fixed2_fd2`, seed 42): all 50 AntMaze tasks of the normal evaluation (`ant_l2_seg`, planner seed 42, budget 350), re-run with read-only hooks that keep every imagined level-2 state of every plan (`sweep.sbatch`).
2. Residual (`l2o_fact_fixed2_resid_fd2`, seed 42): per-task success from the normal evaluation (`results/l2o_fact_fixed2_resid_fd2/ant_l2_seg/p42/metrics.yaml`).

Positions:
1. Each imagined level-2 state is read out as an (x, y) position with a ridge read-out fitted on training episodes of the same checkpoint (`fit_posprobe.py`).
2. The maze map is OGBench `medium`, maze unit 4 m, offset 4 m.

Measures per plan (one plan = one planning call; 10 imagined states p0..p9):
1. Imagined move through a wall: some imagined move p_k -> p_(k+1) has a point at least 0.5 m inside a wall cell (41 points along the move).
2. Progress lost: some imagined state p_k is at least 2 m farther from the goal than an earlier imagined state of the same plan. Distance to the goal is the shortest path through the open maze (0.25 m grid).

Measures per task:
1. W = fraction of plans with an imagined move through a wall.
2. E = fraction of plans with progress lost.

Selection:
1. Keep the tasks where plain fails in the re-run and the residual succeeds in its normal evaluation.
2. Take the task with the largest min(W, E). Ties: the larger W + E, then the lower task id.

Moments shown in the video (both from the chosen task's plain run):
1. "imagined move through the wall": the plan whose imagined move goes deepest into a wall.
2. "progress lost": the plan with the largest progress lost, other than the plan of moment 1 if another plan has progress lost.

Data note (added 9 Dec, 18:50, after a first scan that mixed valid and invalid chunks; the rule itself is unchanged):
1. In a CPU (OSMesa) process that runs several evaluation chunks, only the first chunk is valid. From the second chunk on, the read-out of the observed state is 5-22 m from the true position (first chunk: 0.2-0.9 m).
2. So the sweep uses one process per task: tasks 0-15 are the first chunks of the packed processes, tasks 16-49 are re-run one task per process (`sweep_pertask.sbatch`).
3. The read-out is checked on every task: median distance between the read-out of the observed state and the true position.

Rule v2 (added 9 Dec, 19:25, after the valid scan of all 50 tasks):
1. Result of rule v1: of the 6 tasks where plain fails and the residual succeeds, none has an imagined move through a wall (W = 0 in all 6); the best is task 44 (W 0, E 0.03). Rule v1 gives no task that shows the first failure mode.
2. Over all tasks, plain's imagined moves go through a wall in 2.3% of plans (36 of 1550) and lose progress in 5.2%; both happen only in tasks where plain fails (25 tasks: mean W 0.045, mean E 0.103; 25 successes: 0 and 0).
3. Rule v2: the same score, min(W, E), over all tasks where plain fails, whatever the residual does. The residual is re-run on the chosen task (one process) for the other half of the video, and its own W and E are reported.

Rule v3 (added 9 Dec, 19:55, on the user's decision that the clip must show the residual reaching the goal):
1. Candidates: the 6 rule-v1 tasks (plain fails in the valid sweep, residual succeeds in its normal evaluation): 6, 10, 20, 25, 44, 48.
2. The residual is re-run on each candidate on CPU, one process per task; a candidate stays only if the residual also succeeds in this re-run.
3. Take the remaining task with the largest plain E; ties: the larger plain max progress lost, then the lower task id. (Plain W is 0 on all 6.)
4. Task 30 is not a candidate: in its valid sweep run plain succeeds (single CPU runs of one task can differ in outcome; the earlier task-30 run failed).

Note (added 22 Dec 2026, on the count in item 2 of Rule v2). The file `failure_scan_per_task.csv` in this folder holds 50 tasks with 31 plans each, which is 1,550 plans. Its column `W` is the share of the plans of a task that contain a move through a wall. The values of `W` times 31, summed over the 50 tasks, give 35 plans (34.999 with the three decimals of the file). The file therefore gives 35 of 1,550 plans, which is 2.3%, and the caption of Figure 3 of the report uses this count. Item 2 of Rule v2 above says 36 of 1550, and this file does not give that count. In the same way, the column `E` gives 80 of 1,550 plans, which is the 5.2% of that item.
