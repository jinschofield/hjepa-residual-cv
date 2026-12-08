# OOD "pieces in a row" task sets: what was built and a costed evaluation plan (Dec 8; nothing here has been evaluated)

Folder: /scratch/js16012/hjepa_home/eval_trajs/ood_pieces (= h_jepa/assets/eval_trajs/ood_pieces). Scripts and logs: /scratch/js16012/tmp/ood_pieces.

## Levels
AntMaze (medium maze, 26 open cells; shortest path in cells between start cell and goal cell; OGBench expert roll-out to the goal, seed 42):
- ant_cells3_n50.pt  -> ../ant/expert_grid_d3_n50.pt (the standard set)        budget 350
- ant_cells6_n50.pt  new, generate_maze_expert_grid_eval_tasks.py --d-low 6 --d-high 6 --rollout-budget 320   budget 725
- ant_cells9_n50.pt  new, --d-low 9 --d-high 9 --rollout-budget 500                                            budget 1100
  Budget rule = the existing sets' rule (3 cells 350, 5 cells 600, 7 cells 850): 125 steps per cell minus 25.
FourRoom (doors on the shortest path between start and goal; expert window of fixed length; 1 distractor):
- fourroom_doors1_goal35_n50_d1.pt   new: two 25-task halves (seeds 42, 43) of generate_fourroom_eval_tasks.py --cross-n-rooms 1 --max-steps 35, merged
- fourroom_doors2_goal75_n50_d1.pt   -> ../fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt (the standard set)
- fourroom_doors3_goal115_n50_d1.pt  -> ../fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt (the "c3" set of Dec 5)
  Eval overrides as for c3: eval.goal_offset_steps = 0.8 x length (28 / 60 / 92), eval.eval_budget = 2.8 x length (98 / 210 / 322).

## In or out of the training distribution (training positions only; train_stats.py, train_stats.json)
AntMaze (25,000 training trajectories of 402 steps): largest cell distance between two positions of ONE trajectory: >=3 cells 52%, >=5 cells 0.3%, >=6 cells 0%.
  Windows: >=3 cells in 0.14% of 40-step and 6% of 77-step windows; no window up to 225 steps spans 6 or more cells (max 5).
  So 3 cells: in distribution; 6 and 9 cells: never inside one training trajectory, only as chains of pieces.
FourRoom (3,750 trajectories of 401 steps): largest door count inside ONE trajectory: >=1 door 79%, >=2 56%, 3 doors 17%.
  Windows: 1 door in 29% of 35-step windows; 2 doors in 8% of 75-step windows; 3 doors in 0.01% of 75-step and 0.9% of 115-step windows.
  So the door levels are NOT out of distribution by trajectory: all three occur inside single trajectories. 3 doors is rare, not absent.
  The training windows' exact length (frameskip x history) was not checked here.

## Evaluation plan (not started; needs the user's go-ahead)
Reuse: FourRoom 2 doors = standard fourroom_l2_seg (all arms, 3x3 seeds); FourRoom 3 doors = cpu_c3 (4 arms + flat, training seed 42, 3 planner seeds);
AntMaze 3 cells = standard ant_l2_seg; AntMaze 5 and 7 cells (af5/af7, GPU) exist as extra levels (7 cells: plain and length loss still queued).
New: FourRoom 1 door (CPU), AntMaze 6 and 9 cells (GPU; CPU AntMaze shards time out).
Cost, training seed 42, plain + all three + flat:
- FourRoom 1 door: 3 models x 1 planner seed = 3 runs x 5 shards (16 cores, est. ~25 min each, scaled from c3 by budget) + 3 merges = 18 jobs, ~3.5 h wall on two cpu_short slots; x3 planner seeds = 54 jobs, ~10 h.
- AntMaze 6 and 9 cells: 3 models x 2 levels = 6 GPU jobs (3 planner seeds in one job, as af5/af7), est. ~4 h (6 cells) and ~6.5 h (9 cells) each, ~31 GPU-hours.
