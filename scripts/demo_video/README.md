# Demo video for slide 1 (Dec 9)

The video shows one AntMaze task, plain (`l2o_fixed2_fd2`) and residual (`l2o_fact_fixed2_resid_fd2`), seed 42, planner seed 42, side by side.

Task rule:
1. Keep the tasks where plain fails in both planner-seed-42 runs (ant_l2_seg and the ambition-log run) and residual succeeds (ant_l2_seg, planner seed 42).
2. Of these, take the task where plain's first plan claims the most progress (smallest planned-final-to-goal distance over observed-to-goal distance, from `results/diag/ambition_l2/l2o_fixed2_fd2_p42.jsonl`).
3. Result: task 30 (ratio 0.72).

Steps:
1. `smoke.sbatch`: render check. Replay recorded states from `visual_antmaze_medium_stitch_val.h5` and compare to the recorded frames. Result: mean absolute error 0.69, max 0.97 (0 to 255 scale).
2. `full.sbatch` (`ARM=<arm>`): the normal evaluation of task 30 only (`HJEPA_SHARD=30/50`), same seeds as the full eval. `run_demo.py` adds read-only hooks. They log the env state at each step and keep all waypoint latents.
3. `posprobe_demo.sbatch`: fit the position read-out (ridge) from level-2 latents for the residual arm.
4. `render.sbatch`: `render_video.py` replays the logged states top-down (CPU, OSMesa) and draws the trail, the waypoint read-outs and the goal. Output: 1920x1080 H.264, 15 fps.

Result on task 30:
1. Plain: 350 steps, goal not reached.
2. Residual: goal reached at step 284.
3. Each plain plan promises to close a median 9% of the latent gap to the goal. After 35 plans the real latent gap shrank by 8%.
