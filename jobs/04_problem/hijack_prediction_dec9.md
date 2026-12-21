# Hijack prediction (written 9 Dec 2026, ~21:45 ET, before any hijack run)

Setup: AntMaze, ant_l2_seg, planner seed 42, budget 350, seed-42 twins (plain l2o_fixed2_fd2, residual l2o_fact_fixed2_resid_fd2).
One CPU process per task. A read-only hook on the top-level (level-2) GD solve records the chosen z sequence (9 steps),
the stored set (queue) and the imagined cost of alternatives under the planner's own cost (get_cost).

Measures:
1. Promised/achieved: per plan, imagined reduction of goal distance at the first waypoint (latent: |o-g|^2 - |w1-g|^2;
   position: read-out geodesic) vs the real reduction before the next replan. Group ratio = sum promised / sum achieved.
2. Off-data: per planned z, nearest-queue distance / median real-vs-real nearest-neighbour distance (queue subsample vs rest).
   "Off-data" = above the 95th percentile of real-vs-real.
3. Hijack: per plan, imagined cost of the chosen sequence vs (a) the same sequence snapped step-wise to the nearest real z and
   (b) K = 64 sequences of real z drawn from the queue. "Off-data wins" = chosen cost < every realistic alternative.

Expectation:
1. Plain, failed tasks: promised/achieved >= 2 (position read-out); solved tasks closer to 1.
2. Plain, failed tasks: median nn-distance ratio of planned z >= 2x; share off-data >= 30%.
3. Plain, failed tasks: off-data plan beats every realistic alternative in imagined cost in >= 50% of plans.
4. Residual lower than plain on 1-3; solved tasks lower than failed tasks on 1-3.
Fails if: plain failed-task nn ratio < 1.5, or off-data wins < 30% of failed-task plans, or residual >= plain on both 2 and 3.

# Addendum (written 9 Dec 2026, 22:01 ET, before computing): progress forgotten during actual planning
Data: the same hijack runs (plain, residual; one process per task) and the plain 50-task valid sweep (hjepa_vision_demo/runs/sweep_valid).
(a) Real paths: plain has lower path efficiency (geodesic progress / path length), more time in already-visited maze cells,
    more heading reversals per 100 steps and less progress per step than the residual; failed < solved on all of these within each arm.
(b) Straight vs turn: progress per step is lower on stretches where the shortest open path starts with a turn, for both arms;
    the plain/residual gap is larger on turning stretches.
(c) Plans noticing progress: movement of the first imagined waypoint between replans / real movement is < 1 for plain
    (plan lags reality), closer to 1 for the residual; consecutive first-move cosine lower for plain (more oscillation).
(d) Within-plan backtracking E: plain > residual, and concentrated in failed tasks.
Fails if the residual is not better than plain on at least two of (a) efficiency, (a) revisits, (c) tracking ratio.
