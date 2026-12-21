# Prediction, filed before any run (8 Dec 2026): does the residual's gain survive a planner with no gradient?

## Why I run this
CTWM (arXiv 2610.01373) already compared a residual JEPA predictor with a direct one. It planned with CEM. Its gain was small and mixed: Reacher and Push-T went down.
My causal account says much of the residual's gain runs through the planner's gradient. The identity route keeps the gradient alive over the plan.
CEM uses no gradient. So my account predicts that the residual helps less under CEM.
The account also says the kept small changes matter on their own in Cube. That part does not need a gradient.

## What I run
- Models: plain (l2o_fixed2) and residual (l2o_fact_fixed2_resid) top levels, evaluation twins at length 2 (_fd2), training seeds 42, 43, 44.
- Environments: FourRoom, Push-T, Cube. Planner seed 42. The same 50 tasks as the gradient runs.
- Change: the top level plans with CEM. The lower level still plans by gradient descent. Everything else is unchanged.
- CEM settings: 90 rounds, the same population as the gradient planner's level 2 (FourRoom 800, Push-T 400, Cube 100), elite fraction 0.1, momentum 0.5, the same start distribution and the same 2–98% clip box. These are the settings of the November CEM configs (ant_l2_cem_l2only.yaml, pusht_l2_cem.yaml).
- Reference: the gradient runs under the same job script (tag wp). FourRoom residual seeds 43 and 44 have no such run, so I run them too.

## Measure
- Gain = residual minus plain, tasks solved (%), mean over the three training seeds.
- Ratio r = gain under CEM ÷ gain under gradient descent, per environment.
- Gradient gains already measured (tag wp): Push-T 44/50/48 against 46/36/36, gain 8.0; Cube 66/52/58 against 40/42/34, gain 20.0; FourRoom 98 against 66/72/60 at seed 42 (seeds 43, 44 to come).

## Prediction and pass rule
1. FourRoom: r ≤ 0.5. Under CEM the residual keeps at most half of its gain.
2. Order: r in FourRoom < r in Cube. FourRoom loses more of its gain than Cube.
3. Cube: r ≥ 0.5. Under CEM the residual keeps at least half of its gain.
- The account passes if 1 and 2 hold. It fails if FourRoom keeps more than three quarters of its gain (r > 0.75).
- Push-T: its gain is 8 points with seed gains of −2, 14 and 12. I make no prediction there. I report it.

## Caveats I accept in advance
- CEM changes both models' success, not only the gain. I judge the gain, not the levels.
- Cube's CEM population is 100. It may be too small for CEM to work at all. If plain and residual both fall below 20%, I call Cube uninformative.
- One planner seed. Three training seeds. Differences under 5 points are noise.
