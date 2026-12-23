# Details Omitted from the Main Text

This file extends Appendix I (Details Moved from the Main Text) of the extended report (`report/report_full.pdf`, source `report/appendix_full.tex`). That appendix holds a part of the moved sentences, and it names this file for the other details.
The appendix letters in this file are those of the extended report, and the section numbers are those of the main text.
It holds the details that I moved out of the main text to shorten it, in the order that they had in that appendix, grouped by the section of the main text that they belong to.
A name in square brackets is a citation key of `report/refs.bib`.

## Abstract

The following statements of the abstract are now made only in the sections that they summarize.

- The latent actions of the top level are macro-actions, which an action encoder produces from segments of real actions. The planner searches the latent actions directly.
- On real data, the top-level predictor keeps the differences between states at the same rate as the real dynamics do.
- I find two failures in planning, which are that one in four new plans reverses the direction of the previous plan and that plans need low-level moves that the agent cannot make.
- With the residual predictor, the agent reaches fewer subgoals and its chosen latent actions are farther from the data.
- The residual predictor also helps a single-level visual world model in four of the six environments that I test.
- I also test interventions at planning time. With a planner that uses no gradient, the gain of the residual predictor remains in FourRoom, which is the only environment that I tested.

## Introduction

- The top level of H-JEPA does not act with real actions.
- As the planner moves its imagined states off the training data, it queries the model at states and latent actions that are absent from the training data.
- Problem. The plain top level erases an off-data change of the state much more than a difference between real states. The erasure is stronger at higher levels of the hierarchy.
- Results. The residual predictor is one part of a recipe that solves far goals in FourRoom and AntMaze.
- Mechanism. When I block the gradient route, I leave every imagined value unchanged. A third intervention erases the kept changes and thus measures their value. Under the cross-entropy method (CEM), which is a planner that uses no gradient, the gain remains in FourRoom (partial result).
- The contributions are listed in the order of the report.
- The learned goal distances that this report and the companion project use are the following: contrastive reinforcement learning (CRL) [eysenbach2022crl], quasimetric reinforcement learning (QRL) [wang2023qrl], Hilbert foundation policies (HILP) [park2024hilp], Time-to-Goal (T2G) [yu2026t2g] and distances trained on positive pairs only.

## Related Work

- In the CTWM paper, under SIGReg, success with the form $\hat z' = z + T(z,a)$ falls from 83.3 to 81.8 in Reacher and from 91.5 to 88.7 in Push-T, and it rises from 64.8 to 78.0 in Cube.
- The full CTWM method adds more than the residual form: (1) a log-determinant regularizer, (2) a penalty of 0.1 on the size of $T$ with $(1+0.1)\,T$ at rollout, (3) a latent dimension of 64, and (4) CEM planning.
- Slow SVReg [ren2026svreg] pairs a gated residual predictor with JEPA planning to keep slowly changing factors.
- ResWAM [wang2026reswam] is a world-action model for robot policies, and it supervises only the change of frozen DINOv3 features.
- ID-WM [zhou2026idwm] is a hierarchical world model with a generated subgoal.

## Background: Planning in H-JEPA

- Planning at level 1. The model-predictive controller compares candidate sequences of real actions by their predicted outcome.
- Training of the top level. I train the top level on latent states of the level below that are stored in a cache.
- Planning at the top level. The planner keeps the sequence of latent actions that ends closest to the goal. The search is initialized from the mean and the spread, per dimension, of a stored set of latent actions from the training data, plus noise.
- Tasks. For the share of tasks solved, a higher value is desired.
- Seeds. The three training seeds of AntMaze, FourRoom, Push-T and Cube are 42, 43 and 44.

## Problem: Model Exploitation at the Top Level

The following details belong to Section 3 (Problem: Model Exploitation at the Top Level).

- Kept share test. In this test no model is trained and no plan is made, and the data are validation windows (`collapse_dec10.py`).
- Three-level plain model (training seed 42). In AntMaze, level 3 keeps 7% of the off-data change against 42% for level 2.
- Fidelity on real pairs. The script is `forward_share_truth_dec10.py`. Pooled over pairs, in all four environments and all three training seeds, the real share is 0.40 to 0.80 in latent space. plain and residual both match it within 0.03 in every run (aside from Cube, plain, seed 42: 0.04).
- Unreachable subgoals in the planning logs of plain (AntMaze, training seed 42). Of the chosen latent actions, 99% lie beyond the 95th percentile of the nearest-neighbor distances between the latent actions of the training data. In 98% of planning steps, the chosen plan has a lower imagined cost under the model than two alternatives: (1) the same plan snapped to real latent actions, and (2) 64 plans of real latent actions.
- The AntMaze task of Figure 4. For each plan of plain, I compare two shares of the latent gap: (1) the share that the plan promises to close, and (2) the share that the agent then closes. plain stays near the start for all 350 steps, whereas residual reaches the goal at step 284.
- Caption of Figure 4. The panels are a top-down replay of the logged states. The imagined waypoints are decoded to positions with a linear read-out. The columns are four times in the video (15 frames per second). The rule for the choice of task and the check of the rendering are in `scripts/demo_video/README.md`.
- The filed prediction of the erasure by level (Section 3, "Problem: Model Exploitation at the Top Level"). The file is `collapse_prediction_dec10.md`.

## Method: The Residual Predictor

The following details belong to Section 5 (Method: The Residual Predictor).

- Caption of Figure 5. The script of panel (a) is `diag_anchor_k.py` (its curves are stored in `report/data/anchor_k_<env>.json`), and the script of panel (b) is `diag_why.py`. Panel (a) shows the full curve over the scale $k$, namely the median imagined move for a latent action scaled to $k$ times its distance from the mean, divided by the median move for the unscaled latent action. The extra move is the value at $k = 4$, where the latent action is scaled to four times its distance from the mean. The dotted line denotes no extra move.
- Kept share at push 0.1 by training seed. In AntMaze, the kept share of residual (81% in the main text) is 83.5%, 83.6% and 77.1% at the three training seeds.
- Residual predictor on real pairs. residual matches the real dynamics as plain does (AntMaze: 60% for the model and 60% for the real dynamics). Off the data, the residual predictor keeps more than the real dynamics keep on the data.
- Kept share at push 0.25 (Figure 5b). The kept share of plain is 0.23 (AntMaze), 0.31 (FourRoom), 0.28 (Push-T), 0.12 (Cube) and 0.65 (Scene). For residual it is 0.79, 0.87, 0.91, 0.75 and 0.99.
- Extra move by environment (the values at $k = 4$ in Figure 5a, as the mean over the training seeds). For plain, the extra move is 1.56 (AntMaze), 1.44 (FourRoom), 1.53 (Push-T), 1.38 (Cube) and 2.59 (Scene). For residual, it is 0.80, 0.57, 0.76, 0.58 and 0.37.
- Reversed plans paired by task (AntMaze, training seed 42). Fewer plans reverse with residual in 35 of 50 tasks. My reading is that a plan that keeps the change that the agent has already made stays consistent with the position of the agent.
- Logged CPU runs of the reversed-plan measure (AntMaze, training seed 42). Note that in these logged CPU runs, plain solves 21 of 50 tasks and residual 25, whereas the GPU evaluations of the same models and seeds give 50% and 46%. Thus I use these runs to describe the planner, and not to compare success.
- Distance of the chosen latent actions from the real latent actions (plan realism, Section 5.2, "Plan Realism: What the Residual Predictor Does Not Change"). The share of chosen latent actions beyond the 95th percentile of the nearest-neighbor distances between real latent actions is 99% for plain and 100% for residual.
- Nearest-neighbor ratio (plan realism, Section 5.2, "Plan Realism: What the Residual Predictor Does Not Change"). The median nearest-neighbor ratio of the chosen latent actions (the distance to the nearest latent action in the stored set, divided by the median nearest-neighbor distance between real latent actions) is 25$\times$ for plain and 34$\times$ for residual. Uniform draws in the box give 32$\times$, and draws from a Gaussian fit to the training set give 13$\times$ to 14$\times$.

## Results

The following details belong to Section 6 (Results: Tasks Solved).

- Single-level world models, AntMaze over three training seeds. The residual single-level model averages 33 over three seeds, although the ordinary model was run at training seed 42 only.
- Caption of Figure 6. The length loss is the companion project's change (variable-length segments, lengths 1 to 3).
- Single-level world models, planner. I plan with the flat gradient planner (one level, real actions).
- Far goals, planner without hierarchy. A flat planner without hierarchy solves 0 of 50 at three doors in FourRoom, in all three planner seeds.
- Residual lower level, Push-T and Cube (Section 6.3, "Single-Level World Models"). In Push-T and Cube (one training seed), the residual lower level helps the plain top level and hurts the top levels that use the length loss (Appendix C, "Additional Results, Tables and Figures" gives the values).
- Far goals, FourRoom at three doors. The share of the combined gain that residual gives alone is 22.7 of 66.7 points.
- Caption of the table "Baselines on Push-T" of Appendix G.2, sentences removed from the main text. The H-JEPA rows use 3 training seeds $\times$ 3 planner seeds and the gradient planner. LeWM + CEM uses LeWM's published settings unless stated. LeWAM uses its released checkpoint. ID-WM is my re-implementation of [zhou2026idwm], training seed 42, scored as in its paper (success checked after each executed plan, at most 15 plans). Sources: LeWM + CEM `results/pusht_lewm/pusht_flat_lewmcem` and `results/pusht_lewm_resid/pusht_flat_lewmcem`; LeWAM `results/lewam_pusht/`; ID-WM `idwm_work/pusht42*`.

## Mechanism: Why the Residual Predictor Helps

The following details belong to Section 7 (Mechanism: Why the Residual Predictor Helps).

- Implementation of the three interventions at planning time of Section 7.1 (Causal Tests with the Gradient Planner). They are set with `ZSNAP_MODE` in `h_jepa/models/jepa.py`.
- Definitions of the interventions in Figure 7. Route blocked: residual with $\hat z_{t+1} = \mathrm{sg}(z_t) + P_\theta$, where sg stops the gradient, which gives the same imagined values but no gradient through the copy. Plain + route: plain with $\hat z_{t+1} = P_\theta + (z_t - \mathrm{sg}(z_t))$, which gives the same values plus an identity gradient. Kept changes erased: every imagined state is replaced by its nearest real state before the next step, with a straight-through gradient.
- Shares of the gain in Section 7.1 (Causal Tests with the Gradient Planner). Every share of the gain in the text comes from the means over the three training seeds in Figure 7.
- Single training seeds in Figure 7. The FourRoom residual values are 98, 98 and 100, the last being the run that is marked *.
- The further test of Section 7.1 (Causal Tests with the Gradient Planner), in which plain carries the departure of each imagined state forward by value. It is set with `ZSNAP_MODE=carry`, and the FourRoom values are 34/26/14 over training seeds.
- CEM in FourRoom, single training seeds (Section 7.2, "Gradient-Free Planning with CEM"). In FourRoom at training seed 42, the success of plain falls from 66 to 22 under CEM, while residual solves 72. The gain under CEM (+50) is larger than under gradient descent (+33), such that the ratio is 1.53. Training seed 43 gives the same result (ratio 2.5), and training seed 44 has a partial residual run (Appendix C, "Additional Results, Tables and Figures"). The gains over the three training seeds are computed with that partial run scored on its finished tasks.
- The account and the CEM result (Section 7.2, "Gradient-Free Planning with CEM"). The CEM result is consistent with the account at the start of Section 7 (Mechanism: Why the Residual Predictor Helps), where the extra move on off-data latent actions biases any search toward unrealistic latent actions.
- The filed rule of the negative result on latent actions as destinations (Section 7.2, "Gradient-Free Planning with CEM"). The file is `transplant_prediction_dec9.md`.

## Dynamics Realism Under a Learned Objective

The following details belong to the three filed predictions on a learned goal distance.

- **Exploitation gap.** I score the imagined endpoint of each chosen plan and the real state that the agent reaches with the same QRL head, and I define the gap as how much closer to the goal the imagined endpoint looks. The gap is measured with training seed 42 and planner seed 42. In FourRoom, the gap of plain minus the gap of residual is $-0.02$ [$-0.05$, $0.00$] (paired bootstrap interval, as for the AntMaze value in the main text).
- **Success with a weaker distance.** I train QRL heads on 100%, 25% and 10% of the training episodes (AntMaze, training seed 42). residual alone + QRL is not shown to differ from plain + QRL at 10% or at 100%.
- **The residual-only model with a learned distance.** In the FourRoom values of E1 at far goals, T2G replaces the model cost and QRL is added to it. The other environments, in which no difference in E1 is shown, are AntMaze, Push-T and FourRoom at standard goals.

## Limitations and Open Problems

- The CEM test covers FourRoom only. Two training seeds are complete, and the third has a partial residual run.

## Conclusion

The following parts of the takeaways were removed from the conclusion. Each of them is stated in the body of the report.

- The plain top level almost erases an off-data change, although it keeps differences between real states at the real rate.
- The residual predictor behaves like plain on real latent actions.
- Under CEM, the gain of the residual predictor remains in FourRoom.
- With a learned goal distance, the residual predictor alone is not shown to solve more tasks than plain with the same distance (aside from FourRoom at far goals with T2G), and the filed rule fails (one training seed).
