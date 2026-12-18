# Residual-only model with learned distances: predictions (Dec 17 2026, written before any submission)

Written by the baseline-matrix agent before any job of this block was submitted.

## Question

Does the residual-only model (`l2o_fact_fixed2_resid`, forced-duration-2 twin, training seed 42) with a learned distance head score above the plain model with the same kind of head?

## Runs

- Model: `l2o_fact_fixed2_resid_fd2` in AntMaze, FourRoom, Cube, Push-T. Training seed 42. Planner seeds 42/43/44. 50 tasks. One planner seed per job.
- Heads, each trained on this model's own training-split level-2 latents (hindsight-relabelled goals; no evaluation trajectory):
  - QRL, added to the model cost (weight 1, power 2), the recipe of the QRL heads on the "both" model (baselines/distance_t2g, 300,000 steps or 400 minutes).
  - T2G, replaces the model cost (weight 1, power 1), clip 24 for AntMaze and FourRoom, 16 for Cube and Push-T, 5 epochs.
- Cells: Cube, FourRoom far (3 doors), AntMaze normal, AntMaze far (5 cells), Push-T, FourRoom normal. In this order.
- On disk already (not re-run): the no-head residual rows in all six cells; the AntMaze QRL head at full data (`distheads_t2g/l2o_fact_fixed2_resid/qrl_f100`, from the Dec 13 coverage study; its evaluation was never run, so it is run here); AntMaze residual + QRL at 10% data (normal 76.7, 5 cells 54.7) and at 25% data (5 cells 65.3).

## Known today (training seed 42, mean over planner seeds)

| cell | residual, no head | plain, no head | plain + QRL | plain + T2G | both + QRL | both + T2G |
|---|---|---|---|---|---|---|
| Cube | 53.3 | 44.7 | 48.0 | 44.7 | 59.3 | 60.7 |
| FourRoom far | 24.0 | 1.3 | 45.3 | 39.3 | 62.7 | 99.3 |
| AntMaze normal | 51.3 | 42.0 | 82.7 | 78.0 | 77.3 | 68.7 |
| AntMaze 5 cells | 5.3 | 8.7 | 68.7 | 68.7 | 56.7 | 59.3 |
| Push-T | 45.3 | 37.3 | 48.0 | 48.7 | 36.0 | 39.3 |
| FourRoom normal | 98.7 | 67.3 | 100.0 | 100.0 | 100.0 | 100.0 |

## Statistic

Per task, the mean success over the three planner seeds. Paired bootstrap over the 50 tasks (10,000 resamples), 95% percentile interval of the difference of means.
- E1 = (residual + head) - (plain + head), same kind of head.
- E2 = (residual + head) - (residual, no head).
"Above" = difference >= +5 points with an interval that excludes 0. "Below" = <= -5 with an interval that excludes 0. Otherwise "no difference shown".

## Predictions per cell (is residual + head above plain + head?)

| cell | residual + QRL | above plain + QRL? | residual + T2G | above plain + T2G? |
|---|---|---|---|---|
| Cube | 52 to 60 | yes, about +6 (weak; 55%) | 52 to 60 | yes, about +10 (60%) |
| FourRoom far | 50 to 70 | yes, about +10 (55%) | 60 to 95 | yes, +20 or more (65%) |
| AntMaze normal | 72 to 84 | no difference shown (70%); full data should be near the 10% value 76.7 | 65 to 80 | no difference shown (65%) |
| AntMaze 5 cells | 55 to 70 | no difference shown or below (the 25% head gave 65.3, plain 68.7) (75%) | 50 to 68 | no difference shown or below (70%) |
| Push-T | 40 to 50 | no difference shown (60%); the both model lost with heads here | 40 to 50 | no difference shown (60%) |
| FourRoom normal | 98 to 100 | no difference shown (ceiling) (95%) | 98 to 100 | no difference shown (ceiling) (95%) |

Reasons, from today's numbers only:
- The both model with a head leads plain with the same head in Cube and FourRoom far, and trails it in AntMaze and Push-T. I expect the residual-only model to follow the same sign with a smaller size, because it has one of the two changes.
- In FourRoom far the residual model without a head (24.0) is between plain (1.3) and both (68.0). T2G in replace mode took the both model from 68.0 to 99.3 and the plain model from 1.3 to 39.3, so I expect the residual model between them.
- In AntMaze the head carries most of the result for every model (plain 8.7 -> 68.7 at 5 cells), so the model difference is small against the head effect.

E2 predictions: residual + head is above residual alone in FourRoom far and in both AntMaze cells (large), not shown in Cube, Push-T (within 5 points either way) and FourRoom normal (ceiling).

Overall verdict rule (fixed now): "the residual alone carries the gain with heads" if E1 is "above" in Cube and in FourRoom far for at least one head kind each, and E1 is not "below" in more than one of the other cells. Otherwise the claim is not supported.

Cost estimate: 36 evaluation units (12 cells x 3 planner seeds), about 20 to 30 GPU-hours; QRL head training about 1.5 GPU-hours (one job); T2G heads on CPU.
