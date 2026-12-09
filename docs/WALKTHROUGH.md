# Code walkthrough: the residual predictor

This guide is a reading order through the code.
It follows one training step and one planning call, and then each test.
Line numbers are for the commit that adds this file.
Paths are relative to the repository root, unless I say otherwise.

## What is the shortest path to the change?

The change is one line.
- `h_jepa/models/jepa.py:297`, in `JEPA.factored_combine`: `if mode == "resid": return state + eps`.
- `eps` is the output of the predictor network. `state` is the current level-2 state.
- Plain is the same network without this call: next state = `eps`.

Everything else in this guide is how that line is reached in training and in planning, and how I test it.

## What are the parts of the model?

Read `h_jepa/models/jepa.py` in this order.
1. `class JEPA` (line 159). One level of the hierarchy: an encoder, an action encoder, a predictor and a store of latent actions.
2. `segment_states_and_actions` (line 120). It cuts the level-1 stream into segments.
   - The level-2 states are the level-1 states at the segment boundaries, encoded again (line 128).
   - The action encoder pools the real actions of each segment into one latent action (line 134).
   - The conditioning is the embedded latent action plus the embedded segment length (line 135).
3. `configure_segmentation` (line 184). It adds the length input `dur_embed` (line 193) and the length head `dur_head` (line 194). These belong to my DL project, but every top level here has them.
4. `configure_factored` (line 281) and `factored_combine` (lines 293–300). Four modes:
   - `full`: state + Delta(latent action, length) + eps.
   - `resid`: state + eps. This is the residual predictor in all my results.
   - `delta`: state + Delta(latent action, length). No state input to the change.
   - `noskip`: Delta + eps. Both networks, no copy of the state.
5. `predict` (line 593) and `rollout` (line 614). The rollout steps the model forward over a planned sequence of latent actions.
   - `embed_actions` (lines 642–657) adds the length embedding. At planning time the length comes from the head or from a forced value.
   - The rollout calls `factored_combine` at lines 693–712, so the residual mode acts in planning as it does in training.

## How is the top level trained?

`h_jepa/train_l3.py` trains one upper level on a cached stream of a frozen lower level.
1. `main` (line 452) reads the flags. The residual flags are `--factored_mode` (line 507) and `--factored_lambda` (line 508).
2. The lower level is loaded and frozen (lines 541–545).
3. `configure_factored` is called and the mode is set on the model (lines 594–596).
4. AdamW with a cosine schedule (lines 603–605).
5. The loop (lines 645–665) calls `level3_losses` for each batch.
6. `level3_losses` (line 267):
   - segments the stream (line 268);
   - predicts the next state (line 273);
   - in the residual, adds the copy of the state (lines 276–278);
   - takes the mean squared error to the next real state (line 286);
   - adds SIGReg against collapse (lines 288–289) and the length loss (lines 381–384).
7. `--factored_lambda 0` turns off the penalty on `eps` (lines 421–422). All residual arms use 0, so the residual has no extra loss term.
8. Each step stores the batch's latent actions (line 681). The planner later reads this store.
9. The checkpoint is saved whole (line 702).

The residual arm adds `--factored_lambda 0 --factored_mode resid` to the plain arm `--mode fixed --stride 2` (see `jobs/torch/launch_fixed_resid.sh`).

## How is a residual lower level trained?

The lower level uses the joint trainer `h_jepa/main_hjepa.py`.
- The override `+level1.factored.mode=resid +level1.factored.lam=0` sets it (read in `h_jepa/hjepa_utils.py:389–392`).
- The level-1 call is `_fac` (`h_jepa/hjepa_utils.py:82`).
- The Cloud Bursting jobs are in `jobs/bursting/lower/`.

## How does the planner use the model?

1. `h_jepa/eval.py:13` calls `run_planning_eval` (`h_jepa/planning_eval.py:442`), which builds the planner (line 218).
2. `h_jepa/hierarchical_solver.py`:
   - `HierarchicalSolver.solve` (line 106) and `_solve_pass` (line 144) plan the top level first. The first planned level-2 state is the waypoint for level 1.
   - `LevelCostModel.get_cost` (line 753): the cost is the distance between the imagined last state and the goal state, in level-2 space.
   - `get_latent_action_queue` (line 714): the planner's stored set of real latent actions.
3. `stable_worldmodel/solver/gd.py`, `GradientSolver` (line 14):
   - `_get_action_prior_stats` (line 163): the start point and start noise come from the stored set.
   - `_get_action_clip_bounds` (line 177): the clip box is the 2% and 98% quantiles of the stored set (lines 195–196).
   - `solve` (line 275): AdamW over the latent actions, clipped to the box after each step (line 376).
4. The settings are in `h_jepa/config/eval/`. FourRoom level 2: 800 samples, 90 steps, learning rate 0.1 (`fourroom_l2.yaml`, lines 71–84).

So the planner differentiates the cost through the rollout. This is where the copy of the state matters: the gradient goes back through `state + eps` as well as through `eps`.

## How do I make an evaluation twin?

`h_jepa/make_forced_dur.py <name> <name>_fd2 2` copies a checkpoint and holds the planned length at 2.
All results compare plain and residual at the same held length.

## Which code makes each claim on the slides?

1. **Tasks solved.** `eval.py` with the `*_l2_seg` configs. Jobs: `jobs/torch/cpu_eval*.sbatch`. Result: `metrics.yaml`, key `success_rate`.
2. **Imagined move of a scaled latent action.** `h_jepa/diag_anchor_k.py` (the latent action scaled about its mean; the slide uses the move at 4x over the move at 1x). Job: `jobs/torch/anchor_k.sbatch`.
3. **Share of a small change kept after one step.** `h_jepa/diag_why.py`, part B (`keep1` at t = 0.25). Table: `jobs/torch/why_table_dec6.py`.
4. **Correlation with success across models.**
   - Script `jobs/torch/fws_corr_dec9.py`, run by `jobs/torch/fwdshare_corr.sbatch` over the model lists in `jobs/torch/fws_arms/`.
   - Output: `results/fws_corr_dec9.json`.
   - The prediction I filed before the run, and its outcome (not met): `jobs/torch/fwdshare_corr_prediction_dec9.md`.
5. **Causal tests.** In `JEPA.rollout`, set by the variables `ZSNAP` and `ZSNAP_MODE` (`h_jepa/models/jepa.py:660–682`).
   - `idcut` blocks the gradient route: the value is `sg(state) + eps`, so the copy carries the value but no gradient (line 671).
   - `idadd` adds the route to plain: same value, plus `state - sg(state)` (line 672).
   - `erase` resets each imagined state to its nearest real state before the step, with a straight-through gradient (lines 681–682). The pool of real states comes from `h_jepa/dump_manpool.py`.
   - Launch: `jobs/torch/launch_erase_envs.sh`. Table: `jobs/torch/zsnap_table_dec6.py`.
6. **Bound on latent actions.** `action_clip_sigma` in `GradientSolver` (`stable_worldmodel/solver/gd.py:45`). Jobs: `jobs/torch/launch_clip.sh`, table `jobs/torch/clip_table.py`.
7. **Prediction error over a rollout.** `h_jepa/diag_error_growth.py` and `h_jepa/diag_compose2.py`.
8. **CEM test (running).**
   - Configs: `h_jepa/config/eval/{fourroom,pusht,cube}_l2_seg_cem2.yaml`. CEM at level 2 only; level 1 keeps gradient descent.
   - `jobs/torch/cem_eval_wrap.py` prints the solver class that was built, so a config that is silently dropped shows up in the log.
   - Jobs: `jobs/torch/cpu_eval_cem.sbatch` through `jobs/torch/cem2_feeder.sh`. Table: `jobs/torch/cem2_table.py`.
   - The prediction I filed on 8 Dec, before any run: `jobs/torch/cem_resid_prediction_dec8.md`.

## What should a reader know before running anything?

- The job scripts keep the absolute paths of my cluster. Change `HJEPA_HOME` and the Python path before use.
- Training needs a GPU. Planning runs on CPU nodes with `solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu`.
- Push-T and the MuJoCo environments render on CPU through a software OpenGL shim. The shim path is in the job scripts.
- The authors' code and README are kept. Their README is `README_HJEPA.md`.
