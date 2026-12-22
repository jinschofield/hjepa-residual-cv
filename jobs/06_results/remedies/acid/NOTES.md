# ACID baseline (Seo et al. 2026, arXiv 2607.02403, Algorithm 1): notes of the worker, 22 Dec 2026

## What the code does
- Module: `/scratch/js16012/H-JEPA_official/h_jepa/acid.py`. Fit script: `h_jepa/fit_acid_idm.py`.
- Hooks (two lines each, off unless `ACID_IDM` is set and `ACID_LAMBDA` is not 0):
  - `models/jepa.py`, in `JEPA.rollout` after the skill-prior block: stores the residual of every planned step as `info["predicted_acid_0"]` (shape candidates x steps). Only a segmented upper level computes it, so level 1 never does.
  - `hierarchical_solver.py`, in `get_cost` before the position-cost block: `cost = acid.augment(self, cost, residual)` when the solver's level equals `ACID_LEVEL` (default 2).
- Backups made before the first edit: `models/jepa.py.bak_dec22_acid`, `hierarchical_solver.py.bak_dec22_acid` (never to be copied back; other workers added hooks after them).
- Cost of one candidate, as coded:
  - c = c_g + w_a * c_a
  - c_g = the goal cost that the level-2 planner already uses (unchanged).
  - c_a = (1/H) * sum over the H planned steps of || a_t - G(zhat_t, zhat_{t+1}) ||^2, with the action standardized per dimension (mean over the 4 action dimensions).
  - w_a = lambda * sigma_g / sigma_a, lambda = 0.07. sigma_g and sigma_a are the standard deviations of c_g and c_a over the candidates of the current call, computed without gradient. The number of level-2 candidates is the number of the evaluation config: AntMaze 200, FourRoom 800, Push-T 400, Cube 100, Scene 100.
  - The weight is computed again at every planner iteration and at the final selection of the best candidate.
- Inverse model G: input = [standardized z_t, standardized (z_{t+1} - z_t)], output = the standardized latent macro-action. MLP with two hidden layers of 256 units and GELU (the layout of `fit_offchart_idm.py`). AdamW, learning rate 1e-3 with 200 warm-up steps and cosine decay, weight decay 1e-4, 20,000 steps, batch 256.
- Training data of G: REAL consecutive top-level states of the TRAINING cache. z = the plain model's level-2 encoder at the boundaries of real length-2 segments, a = the plain model's latent macro-action of the real segment. Up to 60,000 windows of three segments each (seed 0), 10% of the windows held out.

## Differences from the paper
1. Inverse model architecture. The paper uses a flow-matching transformer (4 layers, width 192) with one Euler step at inference. I use a regression MLP.
2. Planner. The paper plans with CEM and names gradient planning as an open extension. Here the level-2 planner is gradient descent (AdamW, 90 steps). The standard deviations of the adaptive weight are taken over the planner's candidates at each iteration (100 to 800, see above), in place of the CEM population (300 in the paper).
3. Level. The cost acts at level 2 of a hierarchy, on latent macro-actions that an action encoder produces. In the paper the actions are real actions of a single-level model.
4. Held-out split. The paper holds out 10% of the transitions. I hold out 10% of the windows (three transitions each), so that no window is in both parts.
5. Training length of the inverse model: 20,000 steps here, 200,000 in the paper (for the transformer).
6. Inverse model input. The second input is the state change in place of the next state. This is the same information.
7. The gradient of the planner passes through G into the imagined states. In CEM there is no gradient.

## Not changed
- The plain world model, the 2-98% box on the latent actions, everything at level 1, and the existing OFFCHART path.

## Inverse models (CPU job 27633560, plain top level, training seed 42)
Error = mean squared error in standardized action units (1.0 = predicting the mean). 162,000 transitions for the fit and 18,000 held out in every environment.

| Environment | State dim | Fit error | Held-out error | Residual on the model's imagined next state, real actions (held-out pairs) |
|---|---|---|---|---|
| AntMaze | 384 | 0.1769 | 0.2588 | 0.1512 |
| FourRoom | 192 | 0.0206 | 0.0232 | 0.0206 |
| Push-T | 192 | 0.0021 | 0.0049 | 0.0058 |
| Cube | 192 | 0.0053 | 0.0067 | 0.0064 |
| Scene | 192 | 0.0119 | 0.0191 | 0.0185 |

- The AntMaze inverse model is much less accurate than the others (it explains about 74% of the action variance). I did not change its settings after I saw this, as the settings were fixed before the fit. The paper reports that ACID tolerates a large error of the inverse model.
- Files: `/scratch/js16012/hjepa_home/ckpts/<env>/<plain>/seed42/acid_idm.pt`.

## Smoke test (CPU job 27634823, Push-T, one task, 4 planner steps per level, rc=0)
- "ACID: level 2 call 0 lambda 0.07 | candidates 400 | sigma_g 46.36080 sigma_a 0.20974 weight w_a 15.47277 | goal cost mean 449.15344 | consistency cost mean 0.65148"
- The cost did not reach level 1 (the job fails if a level-1 line appears).
- The first candidates have a consistency cost of 0.65, against 0.006 for real actions in Push-T.
- An earlier smoke job (27634620) failed before any planning, on my own override `eval.eval_budget=6` (an assertion of the evaluation). The ACID code was not involved.

## Forced deviations and incidents
- None in the method. The hyperparameters are those of the SPEC.
- I tried `--exclude` for the known bad nodes after the evaluation jobs had bounced off gh119/gh120 several times. The cluster refuses that option, so I removed it again and no job was submitted with it. The jobs keep the bounce-and-resubmit rule of the user's job files, which changes their job ids. Find them by name: `squeue -u js16012 -n b22_acid_ant,b22_acid_fourroom,b22_acid_pusht,b22_acid_cube,b22_acid_scene`.
- `scontrol update` of my own pending jobs is refused on this cluster ("Unspecified error"), so I cancelled and resubmitted my pending evaluation jobs twice to change their dependency (all were still pending).

## Jobs and results
See `jobs.txt`. Result paths: `/scratch/js16012/hjepa_home/results/<plain>_fd2/<env>_l2_seg_acid/p4{2,3,4}/metrics.yaml`, with `<plain>` = `l2o_fixed2` (ant) or `<env>_l2o_fixed2`.
