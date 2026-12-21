# Search test of the residual: predictions written before any result (Dec 6, evening)

Known: plain and residual predict equally well on the data (compose2, one step and open loop). Blocking off-data latent actions recovers the
residual's gain only in Push-T. On real FourRoom tasks the first plan lands for 0.28 (plain) and 0.96 (residual).

Test: diag_gradflow.py. Validation windows of 8 true segments (the true plan exists in both models) and, for AntMaze and FourRoom, the 50 real tasks.
Same search as the planner. 300 steps recorded; the planner's early stop is applied to the record.

Hypothesis S (search): the residual helps because the planner's search finds a good plan in it, and does not in plain.
- S predicts: left at the planner's stop is clearly lower for residual than plain in the windows, in every environment where the residual helps,
  while true_left is the same.
- S1 (slow search): plain catches up when the search runs 300 steps (gap at 300 less than half of the gap at the stop).
- S2 (stuck search): plain does not catch up at 300 steps.
- Model cause candidates: persist_k below 1 in plain and near 1 in residual (plain forgets early moves); grad_k uneven in plain.
Falsifier of S: left at the stop is the same for plain and residual in the windows (within 0.05) in AntMaze and FourRoom. Then the search on
reachable goals is not where the residual acts, and the task bed (far goals) decides.

## Second pass (written 17:55, after partial first-pass results: windows equal; FourRoom far goals plain stalls at 0.82, residual reaches 0.08 at 300 steps, 1 seed)
Hypothesis M (manifold): plain's imagined states stay near real states, where the far distance is flat, so the search has no slope. The residual's
imagined states can leave the real states and move along the straight line to the goal in state space, so the score keeps falling.
- M predicts on far goals: offman_k of the residual's found plan well above 1 and above plain's, growing with k; plain's near offman_true_k.
- M predicts the residual's read-out positions advance toward the goal (xyprog_k rising) roughly along the straight line (xydev_k small).
Falsifier: the residual's offman_k is no higher than plain's. Then the residual's plan stays on real states and reaches the goal through them.

## Third pass (written 18:40, after the second pass)
Seen: on far goals the residual's imagined states at the planner's stop are far from real states and farther along the plan (FourRoom 12 to 35
nearest-neighbour units, AntMaze 2.7 to 9.7; true-plan rollouts 3 to 6.5 and 1.8 to 3.4), while its score falls; plain's do not grow along the plan
and its score does not fall. Windows: no difference.
Causal test in imagination (GF_MAN=1): the same search for the residual, with a penalty that keeps imagined states as near real states as
true-plan rollouts are.
- If leaving the real states is how the residual's search gets its slope: with the penalty the residual stalls on far goals like plain
  (left at the stop above 0.6 in FourRoom, arrive share near plain's 0.02 to 0.07 even at 300 steps).
- Falsifier: with the penalty the residual still lands (left at 300 steps below 0.2 in FourRoom). Then it reaches far goals through
  near-real states, and the excursion is a by-product.
Control: the same penalty on the validation windows must not stop landing there (true plans satisfy it).

## Task-success version (written 19:40, before any result): MANCOST in the real planner, FourRoom, CPU, planner seed 42, 50 tasks
Offline result first: with imagined states kept near real states the residual's far-goal first plans land 0.00 to 0.02 (FourRoom, 3 seeds) against
0.48 to 0.76 without, plain 0.00 to 0.04; AntMaze 0.06 to 0.14 against 0.24 to 0.40, plain 0.16 to 0.20.
Normal FourRoom success: plain 66 / 72 / 60, residual 98 to 100.
Prediction: residual + MANCOST (weight 1) falls to plain's level (below 80 in every seed). Weight 0.3 falls less than weight 1.
Control: plain + MANCOST (weight 1). If plain also falls far below its own 66, the term breaks planning in general and the test is uninformative.
Falsifier: residual + MANCOST stays above 90.

## Interim note, about 20:45 (partial shards only, before the extra runs below were launched)
Partial: residual + MANCOST w=1 about 44 / 52 / 34 (3 seeds, 32 to 40 of 50 tasks); w=0.3 about 82; plain + MANCOST w=1 about 33 (baseline 66).
By the rule written above, the control fails: plain also falls far below 66, so w=1 is a general handicap and the absolute drop is not evidence.
Extra runs launched now: plain at w=0.3 and w=1 for all 3 seeds, residual at w=0.3 for all 3 seeds. The only quantity I will read from them is the
GAP residual minus plain at w = 0, 0.3, 1 (3 seeds). Prediction: the gap shrinks with the weight (about 30 points at 0, clearly less at 1).
Falsifier: the gap at w=1 is as large as at w=0 (within 5 points). Caveat stated in advance: a gap that shrinks only because both arms approach the
floor is weak evidence; I will also report success by task distance.

(Clock note added 19:30: the "about HH:MM" times in the headings of this file were my estimates and run up to four hours ahead of the real clock. The order of the entries is right; each prediction was written before its jobs were submitted. File and job submit times are the record.)
