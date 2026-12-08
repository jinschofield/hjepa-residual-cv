# Which part of the stored set carries the length-loss gain in FourRoom TASK SUCCESS? Prediction (written 11:49 EST, 07 Dec 2026, before the real runs were submitted;
# the smoke 25909070 and its check 25909071 were queued but had not started)

Runs: FourRoom, length-loss models fourroom_l2o_rand_uni, _ts43, _ts44 (the _fd2 twins), planner seed 42, 50 tasks, config fourroom_l2_seg, 10 shards,
the q2 runs' job file (cpu_eval_wp.sbatch) with QUEUE_OVERRIDE = the q2 runs' len2_queue.pt and QUEUE_OVERRIDE_PARTS:
 q2m  = mean only (start point of the search from the length-2 set; noise size and clip box stay the model's own)
 q2b  = box only (clip box from the length-2 set)
 q2mb = mean and box
 q2s  = noise size only (std)
Switch: hierarchical_solver.py, LevelCostModel._queue_override_parts (backup hierarchical_solver.py.bak_parts). Unset = Dec 6 behaviour, code path untouched.

## Numbers seen before this prediction
- Task success, tasks solved %, per model seed (42, 43, 44): unchanged (tag wp) 100, 86, 88 (mean 91.3); whole length-2 set (q2) 84, 58, 70 (mean 70.7);
  plain 66 (coordinator's figure). The whole swap loses 16, 28, 18 points (mean 20.7).
- Imagined-plan diagnostics (A11, best of 32 candidates arrives, 50 tasks, one planning call from the task start): base 0.24 (0.18-0.30); mean only 0.13 (0.10-0.18);
  box only 0.26 (0.20-0.32); mean and box 0.09 (0.08-0.10); noise size only 0.33 (0.30-0.36); whole length-2 set 0.03; plain 0.03.
  Moves in the found plan: 1.19 | 1.09 | 1.17 | 1.00 | 1.20 | 0.94; plain 1.01.
- NOT seen: any task-success number for a partial swap; the move sizes in executed plans of the wp and q2 runs (wplog) in real-move units.

## Predictions with pass / fail numbers (mean of the three model seeds; one task is 2 points in one seed, 0.67 in the mean)
- q2m: loses at least half of what the whole swap loses: mean <= 81.  FAIL if mean >= 86.
- q2b: loses little: mean >= 86.  FAIL if mean <= 81.
- q2s: loses nothing: mean >= 86.  FAIL if mean <= 81.
- q2mb: close to the whole swap: mean <= 81 (expected 70 to 78).  FAIL if mean >= 86.
- Between 81 and 86 = undecided for that tag (three seeds of 50 tasks cannot resolve 5 points).
My confidence is lower than the imagined-plan numbers suggest: the real planner uses 200 candidates and replans every few steps, so a bad start point can be
repaired; I would not be surprised if q2m loses less than half.

## What would contradict the move-size reading
The reading: the stored set of a length-loss model makes the search use bigger moves, and the bigger moves are what solve more tasks.
From the wplog I will report, per tag, the median first move of the executed plan (|first waypoint - current state|) and the mean move over the plan
(|last waypoint - current state| / number of moves), in real length-2 moves (unit from planspread_fourroom.json), next to the wp and q2 runs.
The reading is contradicted if
 (a) a tag loses at least half of the q2 loss in success while its executed-plan moves stay within 5% of the unchanged run's, or
 (b) a tag keeps success (>= 86) while its executed-plan moves fall to the q2 runs' level (closer to q2 than to unchanged), or
 (c) across the six settings (wp, q2, q2m, q2b, q2mb, q2s) success does not rise with move size (rank correlation <= 0).
It is supported if success orders with move size across the settings (rank correlation >= 0.7).

## Results
(to be appended)
