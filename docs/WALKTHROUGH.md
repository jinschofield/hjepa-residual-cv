# Code walkthrough: the residual predictor

This guide is a reading order through the code.
It follows one training step and one planning call, and then each test of the report.
Line numbers are for the commit that last changes this file.
Paths are relative to the repository root, unless I state otherwise.
Section numbers refer to the submitted report (`report/main.pdf`), and a letter is one of its appendices.
The extended appendix and the long Agent Log are parts of the extended report (`report/report_full.pdf`).

## What is the shortest path to the change?

The change is one line.
- `h_jepa/models/jepa.py:298`, in `JEPA.factored_combine`: `if mode == "resid": return state + eps`.
- `eps` is the output of the predictor network, and `state` is the current level-2 state.
- The plain model is the same network without this call: next state = `eps`.

Everything else in this guide is how that line is reached in training and in planning, and how I test it.

## What are the parts of the model?

Read `h_jepa/models/jepa.py` in the following order.
1. `class JEPA` (line 160). It is one level of the hierarchy: an encoder, an action encoder, a predictor and a stored set of latent actions.
2. `segment_states_and_actions` (line 120). It cuts the level-1 stream into segments.
   - The level-2 states are the level-1 states at the segment boundaries, encoded again (line 128).
   - The action encoder pools the real actions of each segment into one latent action (line 134).
   - The conditioning is the embedded latent action plus the embedded segment length (line 136).
3. `configure_segmentation` (line 185). It adds the length input `dur_embed` (line 194) and the length head `dur_head` (line 195). These belong to my DL project, but every top level here has them.
4. `configure_factored` (line 282) and `factored_combine` (lines 294 to 301). There are four modes.
   - `full`: state + Delta(latent action, length) + eps.
   - `resid`: state + eps. This is the residual predictor in all my results.
   - `delta`: state + Delta(latent action, length). The change has no state input.
   - `noskip`: Delta + eps. Both networks are used, with no copy of the state.
5. `predict` (line 594) and `rollout` (line 615). The rollout steps the model forward over a planned sequence of latent actions.
   - `embed_actions` (lines 643 to 659) adds the length embedding. At planning time the length comes from the head or from a forced value.
   - The rollout calls `factored_combine` at lines 694 to 713, so the residual mode acts in planning as it does in training.

## How is the top level trained?

`h_jepa/train_l3.py` trains one upper level on a cached stream of a frozen lower level.
1. `main` (line 532) reads the flags. The residual flags are `--factored_mode` (line 590) and `--factored_lambda` (line 591).
2. The lower level is loaded and frozen (lines 629 to 633).
3. `configure_factored` is called, and the mode is set on the model (lines 681 to 683).
4. The optimizer is AdamW with a cosine schedule (lines 694 to 696).
5. The epoch loop (line 741) calls `level3_losses` for each batch (line 761).
6. `level3_losses` (line 275) does the following.
   - It segments the stream (line 276).
   - It predicts the next state (line 281).
   - In the residual predictor, it adds the copy of the state (lines 284 to 286).
   - It takes the mean squared error to the next real state (line 294).
   - It adds SIGReg against collapse (lines 298 and 299) and the length loss (lines 395 to 398).
7. `--factored_lambda 0` turns off the penalty on `eps` (lines 439 and 440). All residual arms use 0, so the residual predictor has no extra loss term.
8. Each step stores the latent actions of the batch (line 782). The planner later reads this stored set.
9. The checkpoint is saved whole (line 803).

The residual arm adds `--factored_lambda 0 --factored_mode resid` to the plain arm `--mode fixed --stride 2`.
`jobs/06_results/launch_l2_arm.sh` launches one arm at one training seed, and `jobs/06_results/launch_fixed_resid.sh` calls it for the residual arm at training seeds 42, 43 and 44.
A training seed other than 42 is set by `TRAIN_SEED` (line 609).

## How is a residual lower level trained?

The lower level uses the joint trainer `h_jepa/main_hjepa.py`.
- The override `+level1.factored.mode=resid +level1.factored.lam=0` sets it (read in `h_jepa/hjepa_utils.py`, lines 389 to 392).
- The level-1 call is `_fac` (`h_jepa/hjepa_utils.py:82`).
- The Cloud Bursting jobs are in `jobs/06_results/bursting/lower/`. This model alone is the residual single-level model of Section 6.3.
- `jobs/06_results/bursting/hier/` trains the four top levels on this frozen lower level (extended appendix).

## How does the planner use the model?

1. `h_jepa/eval.py:17` calls `run_planning_eval` (`h_jepa/planning_eval.py:442`), which builds the planner with `build_solver` (line 216).
2. `h_jepa/hierarchical_solver.py` holds the hierarchy.
   - `HierarchicalSolver.solve` (line 106) and `_solve_pass` (line 144) plan the top level first. The first planned level-2 state is the subgoal for level 1.
   - `LevelCostModel.get_cost` (line 762): the cost is the distance between the imagined last state and the goal state, in level-2 space.
   - `get_latent_action_queue` (line 720): the planner's stored set of real latent actions.
3. `stable_worldmodel/solver/gd.py` holds `GradientSolver` (line 14).
   - `_get_action_prior_stats` (line 163): the start point and the start noise come from the stored set.
   - `_get_action_clip_bounds` (line 177): the clip box is the 2% and 98% quantiles of the stored set (lines 195 and 196).
   - `solve` (line 275): AdamW over the latent actions, clipped to the box after each step (line 376).
4. The settings are in `h_jepa/config/eval/`. FourRoom level 2 uses 800 samples, 90 steps and learning rate 0.1 (`fourroom_l2.yaml`, lines 71 to 84).

As a result, the planner differentiates the cost through the rollout.
The copy of the state matters at this step, because the gradient goes back through `state + eps` as well as through `eps`.

## How do I make an evaluation twin?

`h_jepa/make_forced_dur.py <name> <name>_fd2 2` copies a checkpoint and holds the planned length at 2.
All results compare the plain and the residual model at the same held length.

## Which code makes each result of the report?

Paths without a folder are relative to `jobs/`.

1. **Tasks solved (6.1, Figure 6a, and Table 1 in Appendix B).** `eval.py` with the `*_l2_seg` configs. Jobs: `scripts/slurm_nyu/eval_with_twin.sbatch`, `06_results/cpu_eval*.sbatch`. Result: `metrics.yaml`, key `success_rate`.
2. **Kept share of an off-data change (3, 5.1, Figure 2).**
   - `04_problem/collapse_dec10.py` pushes a real state a tenth of the way toward a far real state and measures the share of the push that one step keeps, at levels 1, 2 and 3.
   - Table and verdict: `04_problem/collapse_dec10_table.py`, which reads `04_problem/collapse_dec10_<env>_{l1,up}.json`.
   - The prediction filed before the runs: `04_problem/collapse_prediction_dec10.md`.
   - Figure 5b uses the same measure at push 0.25: `h_jepa/diag_why.py`, part B (`keep1` at t = 0.25). Table: `05_method/why_table_dec6.py`.
3. **Share kept on pairs of real segments (3, 5.1).** `04_problem/forward_share_truth_dec10.py`, job `04_problem/fshare.sbatch`.
4. **Planning logs (3, 5.1, 5.2).**
   - `04_problem/hijack/hijack_run.py` adds a read-only hook on the top-level search and logs the chosen latent actions, the stored set and the imagined cost of alternatives.
   - `04_problem/hijack/hijack_analyze.py` and `04_problem/hijack/paired.py` compute the reversed plans and the distance of the chosen latent actions from the data.
   - `04_problem/hijack/reach_q.py` computes the subgoals reached. A subgoal is reached if the squared-distance ratio is below 0.25, meaning the real state is within half the planned distance.
   - Tables: `04_problem/hijack/tables/`.
5. **Imagined move of a scaled latent action (3, 5.1, Figure 5a).** `h_jepa/diag_anchor_k.py` scales the latent action about its mean. The figure uses the move at 4x over the move at 1x. Job: `05_method/anchor_k.sbatch`.
6. **Correlation with success across models (7, extended appendix).**
   - Script `07_mechanism/fws_corr_dec9.py`, run by `07_mechanism/fwdshare_corr.sbatch` over the model lists in `07_mechanism/fws_arms/`.
   - Output: `results/fws_corr_dec9.json`, also at `report/data/fws_corr_dec9.json`.
   - The expectation that I filed before the run, and its outcome (not met): `07_mechanism/fwdshare_corr_expect_dec9.md`.
7. **Causal tests (7.1).** They are in `JEPA.rollout`, set by the variables `ZSNAP` and `ZSNAP_MODE` (`h_jepa/models/jepa.py`, lines 661 to 683).
   - `idcut` blocks the gradient route: the value is `sg(state) + eps`, so the copy carries the value but no gradient (line 672).
   - `idadd` adds the route to plain: the same value, plus `state - sg(state)` (line 673).
   - `erase` resets each imagined state to its nearest real state before the step, with a straight-through gradient (lines 682 and 683).
   - `carry` (plain only) carries the departure from the nearest real state by value (lines 679 to 681).
   - The pool of real states comes from `h_jepa/dump_manpool.py` (job `07_mechanism/manpool.sbatch`).
   - Launch of the erase runs: `07_mechanism/launch_erase_envs.sh` through `06_results/cpu_eval_wp.sbatch`. Table: `07_mechanism/zsnap_table_dec6.py`. Prediction: `07_mechanism/zsnap_prediction_dec6.md`.
8. **Bound on latent actions (long Agent Log).** `action_clip_sigma` in `GradientSolver` (`stable_worldmodel/solver/gd.py:45`). Jobs: `07_mechanism/launch_clip.sh`, table `07_mechanism/clip_table.py`.
9. **Prediction error over a rollout (7.2, and Figure 9 in Appendix B.1).** `h_jepa/diag_compose2.py` (job `05_method/compose2.sbatch`) and `h_jepa/diag_error_growth.py`. The report uses `diag_compose2.py`.
10. **CEM test (7.2, with the values by training seed in the extended appendix).**
    - Configs: `h_jepa/config/eval/{fourroom,pusht,cube}_l2_seg_cem2.yaml`. CEM runs at level 2 only, and level 1 keeps gradient descent.
    - `07_mechanism/cem_eval_wrap.py` prints the solver class that was built, so a config that is silently dropped appears in the log.
    - Jobs: `07_mechanism/cpu_eval_cem.sbatch` through `07_mechanism/cem2_feeder.sh`. Table: `07_mechanism/cem2_table.py`.
    - The prediction that I filed on 8 Dec, before any run: `07_mechanism/cem_resid_prediction_dec8.md`.
    - Note that only FourRoom has CEM results. Push-T and Cube were not run.
11. **Transplant test (7.2, with the table in the extended appendix).** `07_mechanism/transplant_dec9.py` applies the latent action of one real segment to the start state of another. Table: `07_mechanism/transplant_table_dec9.py`, output `07_mechanism/transplant_table_dec9_out.txt`. Rule: `07_mechanism/transplant_prediction_dec9.md`.
12. **Learned goal distance (extended appendix).**
    - The cost hook is in `LevelCostModel.get_cost` (`h_jepa/hierarchical_solver.py`, lines 828 to 845). `DISTCOST` names the head file, and `DISTCOST_ONLY=1` replaces the model cost.
    - The heads are in `baselines/distance/` (CRL, QRL, HILP) and `baselines/distance_t2g/` (T2G, QRL on a share of the episodes).
    - Exploitation gap: `HJEPA_WPLOG_ALL=1` logs every imagined top-level state of the chosen plan (`h_jepa/hierarchical_solver.py:522`), and `08_learned_distance/exploit_gap/exploit_gap.py` scores the log.
    - Reduced data: `08_learned_distance/t2g/cov_train.sbatch`, and the cells in `report/scripts/coverage_cells.py`.
    - Residual-only model with a head (pending): `08_learned_distance/bm16/rh_worker.sbatch` and `08_learned_distance/bm16/resid_heads.md`.
13. **Published remedies (4, 8, C.1).** Each remedy is a module of its own, and each of its hooks in the shared files is off unless its flag or its variable is set.
    - AWM: `h_jepa/awm.py`. The flags `--awm_z` and `--awm_a` (`h_jepa/train_l3.py:565`) turn on the adversarial prediction loss in `level3_losses` (lines 296 and 297).
    - Skill-JEPA: `h_jepa/skillvae.py`. The flag `--skill_vae_beta` (`h_jepa/train_l3.py:563`) attaches the VAE (lines 691 and 692), which acts in `segment_states_and_actions` (`h_jepa/models/jepa.py:135`).
    - ACID: `h_jepa/acid.py`, with the inverse model of `h_jepa/fit_acid_idm.py`. The variables `ACID_IDM` and `ACID_LAMBDA` turn on its cost, which `LevelCostModel.get_cost` adds (`h_jepa/hierarchical_solver.py`, lines 810 to 812).
    - GRASP: `h_jepa/grasp.py`. The variable `GRASP=1` replaces the gradient planner of level 2 (`h_jepa/hierarchical_solver.py`, lines 373 and 374).
    - Jobs: `06_results/remedies/`. Settings: `docs/baselines_spec_dec22.md`. Predictions: `docs/baselines_prediction_dec22.md`. Differences from the papers: `docs/baselines_differences_dec22.md`.
    - Checks: `06_results/remedies/check_cells.py` prints the settings of each finished run and no success value. Planning time (Section 4): `06_results/remedies/planner_cost.py`.
    - Figure 8, Table 2 and Table 3: `report/scripts/baselines_table.py --tex` writes the rows of both tables and `report/data/baselines_dec22.json`, and `report/scripts/make_figure_remedies.py` draws the eight panels of the figure from that file. Six panels show the standard goals, and two panels show the far goals.
14. **Hand checks (A.3).** `scripts/hand_checks.sh` prints six checks that only read files. The checks cover (1) the training configurations of the plain and the residual FourRoom models, (2) the changed line of the model, (3) the causal tests, (4) two values of Table 2 from the raw result files, (5) the tasks and the planner settings of the two models, and (6) the commit of the predictions for the published remedies. The script writes no file, submits no job and loads no model.

## What should a reader know before running anything?

- The job scripts keep the absolute paths of my cluster. Change `HJEPA_HOME` and the Python path before use.
- Training needs a GPU. Planning runs on CPU nodes with `solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu`.
- Push-T and the MuJoCo environments render on CPU through a software OpenGL shim. The shim path is in the job scripts.
- On CPU nodes, a process that evaluates more than one chunk of AntMaze tasks renders the later chunks wrongly (Appendix A.2). `jobs/00_setup/osmesa_chunk_fix_proposal.md` describes the cause.
- The authors' code and README are kept. Their README is `docs/HJEPA_upstream.md`.
