# The residual predictor for planning in a hierarchical visual world model (CSCI-GA 2271, Agent track)

This repository holds the code, the job scripts and the report of my Computer Vision course project.
The project studies the top level of H-JEPA, a hierarchical JEPA world model that is trained from pixels and plans by gradient descent over latent actions.
The planner moves its imagined states off the data, and the plain top level almost erases such a change.
I replace the plain predictor with a residual predictor, which outputs the change of the state, and I test why this helps the planner.
All numbers in this file come from the submitted report (`report/main.pdf`), or from the extended report (`report/report_full.pdf`) where this file says so.

## Names

The report uses three names for the models of the top level.

- RH-JEPA is H-JEPA with the residual predictor at level 2 (code name `l2o_fact_fixed2_resid`).
- RLH-JEPA is H-JEPA with the residual predictor and the length loss at level 2 (code name `l2o_fact_uni_resid`).
- plain is H-JEPA with the plain predictor at level 2 (code name `l2o_fixed2`).

The rest of this file, the older documents, the result folders and the scripts say "residual" for RH-JEPA and "residual + length loss" for RLH-JEPA.

## Where is everything?

| Folder or file | What it holds |
|---|---|
| `report/` | The submitted report (`main.pdf`, `main.tex`), the extended report (`report_full.pdf`), their appendices, their figures, the scripts that draw them (`report/scripts/`), the small data files that they read (`report/data/`), the table rows that a script writes (`report/tables/`) and the claim audit (`CLAIM_AUDIT.md`) |
| `h_jepa/` | The H-JEPA code of its authors, with my changes: the residual predictor, the planner hooks, the diagnostics (`diag_*.py`) and the four published remedies that serve as baselines (`awm.py`, `acid.py` with `fit_acid_idm.py`, `grasp.py`, `skillvae.py`) |
| `stable_worldmodel/` | The environment and evaluation library that H-JEPA uses, including the gradient planner (`solver/gd.py`) |
| `baselines/` | The learned goal distances (CRL, QRL and HILP in `distance/`, and T2G in `distance_t2g/`), the ID-WM re-implementation (`idwm/`) and the LeWAM adapter (`lewam_port/`) |
| `jobs/` | The job scripts, grouped by the part of the report that they serve (see `jobs/README.md`) |
| `scripts/` | The data collection scripts (`scripts/data/`), the basic Slurm scripts for training and evaluation (`scripts/slurm_nyu/`), the scripts of the AntMaze videos behind Figures 3 and 4 (`scripts/demo_video/`) and `scripts/hand_checks.sh`, which prints six read-only checks that a reader can compare with the report by hand |
| `docs/` | A reading order through the code (`WALKTHROUGH.md`), the literature review, the shared bibliography, the settings, the filed predictions and the differences from the papers of the baseline comparison (`baselines_spec_dec22.md`, `baselines_prediction_dec22.md`, `baselines_differences_dec22.md`), four files of details that the extended appendix names (`additional_results_details.md`, `details_omitted_from_main_text.md`, `learned_distance_details.md`, `transplant_test_details.md`), the README of the H-JEPA authors (`HJEPA_upstream.md`) and older notes (`docs/archive/`) |
| `results/` | `fws_corr_dec9.json`, the output of the script that correlates the two properties with success across models, whose figure is in the extended appendix (a copy is in `report/data/`) |
| `logs/archive/` | Logs of early sanity and smoke runs from November. No reported result cites them. |
| `ENV.md`, `requirements.txt`, `pyproject.toml` | The environment |

### What is in each job folder?

| Folder | Part of the report |
|---|---|
| `jobs/00_setup/` | Data and environment checks, and the check of the rendering bug that the Agent Log describes (Appendix A.2). This folder produces no reported number. |
| `jobs/04_problem/` | Section 3: the kept share (Figure 2), the share kept on real pairs, and the planning logs |
| `jobs/05_method/` | Sections 3 and 5: the extra move of a scaled latent action (Figure 5a) and the kept share at push 0.25 (Figure 5b). Section 7.2 and Appendix B.1: the open-loop error (Figure 9) |
| `jobs/06_results/` | Section 6: training and evaluation of every model, single-level models and far goals (Figure 6, and Table 1 in Appendix B). Section 8 and Appendix C: the four published remedies (`remedies/`) and other planners on Push-T. Extended appendix: the residual lower level and the comparison of compute |
| `jobs/07_mechanism/` | Section 7: the causal tests, CEM and the transplant test. Extended appendix: the properties against success. Long Agent Log: the earlier tests |
| `jobs/08_learned_distance/` | Extended appendix: the learned goal distances |
| `jobs/archive/` | Scripts that serve no reported result |

The folder numbers follow an earlier numbering of the sections, and the table above gives the present sections.
Sections 1, 2 and 9 to 11 (introduction, background, related work, limitations and conclusion) need no runs of their own, and Section 4 uses the runs of Section 8.
The extended appendix and the long Agent Log are parts of the extended report (`report/report_full.pdf`).
Each job folder has a `README.md` that says which figure or claim it produces and on which cluster it ran.

## Which branch holds what?

The repository on GitHub has one branch, `main`.
This branch holds everything that this file lists, which is the code, the job scripts, the report and the documents.
My working copy on the cluster has a second branch, `ugstr`, which is the snapshot of 10 November (commit `ad9cb8b`).
The branch `ugstr` is not on GitHub, and `main` contains every commit of it.

## What are the deliverables?

- `report/main.pdf` is the submission. Its main text is within the limit of 9 pages, and the references and three appendices follow it.
- Appendix A of the submission is the Agent Log, and its source is `report/agent_log.tex`. Appendix B (Experimental Set-up) and Appendix C (Baselines) are in `report/appendix.tex`. Appendix B also holds Table 1 and Figure 9, and Appendix C holds the tables of the baselines.
- `report/report_full.pdf` is the extended report, and it is not the submission. It holds the same main text, the long form of the Agent Log (`report/agent_log_full.tex`) and the extended appendix (`report/appendix_full.tex`), and `report/full.tex` builds it. The main text of the submission cites this appendix as "the extended appendix". The extended report numbers its figures, tables and appendices on its own, and this file cites it without numbers.
- The file `report/graveyard.tex` is a table of abandoned ideas. It is kept in the repository, and it is not part of either report.
- `report/CLAIM_AUDIT.md` traces the numbers of the report to their result files.
- `docs/WALKTHROUGH.md` is a reading order through the code, with line numbers.
- The repository holds no talk.

## What do I study?

I study the top level of H-JEPA, a hierarchical JEPA world model that is trained from pixels and plans by gradient descent over latent actions.
The planner may choose any latent action inside a box around the training latent actions.
As a result, its imagined states leave the training data.
I aim to determine how the top level carries such an off-data change of the state forward, and what this does to planning.
I test six visual environments: AntMaze, FourRoom, Push-T, Cube, Scene and Reacher.

## What is the problem?

The plain top level almost erases an off-data change of the state (Section 3 of the report).
- I define the kept share as the share of a small push of the state that one predicted step keeps. In AntMaze, the plain level 2 keeps 11% and the plain level 1 keeps 38%.
- On pairs of real segments, the plain model keeps differences at the real rate (AntMaze: 59% against a real 58%).
- In the AntMaze planning logs of the plain model, 24% of new plans reverse, and the agent reaches 31% of the subgoals that the plans propose.

The report names these failures model exploitation (Sections 1 and 3).

## What is the change?

The residual predictor outputs the change of the state, and the model adds the change to a copy of the state.

    plain:     next state = predictor(state, latent action)
    residual:  next state = state + predictor(state, latent action)

The network, the loss, the data and the planner are the same for both.
The residual form is not new (Section 9).
My contribution is the account of why it helps a planner over latent actions.

## What does the residual predictor change?

The residual predictor improves dynamics realism, meaning how the model carries a change of the state forward (Section 5.1).
- In AntMaze, the residual level 2 keeps 81% of an off-data change, whereas the plain level 2 keeps 11%.
- In the AntMaze planning logs, 16% of the plans of the residual model reverse, against 24% for the plain model.

The residual predictor does not improve plan realism, meaning whether the agent can reach the subgoals that a plan proposes (Section 5.2).
- The agent reaches 24% of the subgoals of the residual model and 31% of the subgoals of the plain model.
- The chosen latent actions of the residual model are farther from the data than those of the plain model.

The residual model is also not more accurate than the plain model in open-loop prediction (Section 7.2, and Figure 9 in Appendix B.1).

## What are the results?

The measure is the share of tasks solved (%) on 50 tasks, and a higher value shows better planning.
The following table gives the standard goals (Section 6.1, Figure 6a, and Table 1 in Appendix B).

| Environment | Plain | Residual | Seeds |
|---|---|---|---|
| AntMaze | 35 | 49 | 3 training x 3 planner |
| FourRoom | 70 | 99 | 3 training x 3 planner (two residual runs are partial) |
| Push-T | 39 | 48 | 3 training x 3 planner |
| Cube | 43 | 56 | 3 training x 3 planner |
| Scene, default goals (20 steps) | 49.3 | 42.0 | 1 training x 3 planner |
| Scene, 80-step goals (extended appendix) | 12 | 16 | 1 training x 3 planner |
| Reacher | 97 | 100 | 1 training x 3 planner |

Note that the residual predictor does not help in Scene at the default goals, and that the value of 16 at 80-step goals rests on one planner seed.

The further results are the following.
- A single-level world model with no hierarchy also solves more tasks with the residual predictor in four of the six environments. The share of tasks solved rises from 15 to 65 in FourRoom, from 21 to 50 in Cube, from 37 to 50 in Push-T and from 23 to 30 in AntMaze (Section 6.3, training seed 42, and the first two rows of Table 1). Scene is about the same (45 to 48), and the residual predictor does not help in Reacher at the hard tolerance.
- At far goals, the residual predictor is one of two components of a combined method, and the other component is the length loss of my Deep Learning project (Section 6.2, Figure 6b, training seed 42). At three doors in FourRoom, plain solves 1.3, the length loss alone 0.7, residual alone 24 and both together 68. At five cells in AntMaze, these values are 8.7, 4.7, 5.3 and 28.7.
- A residual lower level does not add to a residual top level (extended appendix).
- Section 8 compares the residual predictor with four published remedies that I apply to the plain top level, which are AWM, ACID, GRASP and Skill-JEPA. Figure 8 shows the tasks solved at standard goals (six panels) and at far goals (two panels). Table 2 and Table 3 in Appendix C give the values of every planner seed. Table 4 in Appendix C gives the four remedies on DROID.

## Why does it help?

My current account has the following three parts (Section 7).
1. In the plain model, a small change in the imagined state is mostly lost after one step.
2. In the plain model, an off-data latent action moves the state too far.
3. As a result, realistic plans look slower than they are, and unrealistic plans look faster.

Note that this account was formed after the CEM results were observed.
Its third part predicts that the searches of the residual model choose more realistic latent actions, and Section 5.2 shows that they do not.

I test the account with three interventions at planning time, and no intervention re-trains a model (Section 7.1, planner seed 42, three training seeds).
- Blocking the gradient route of the copy (values unchanged) lowers FourRoom from 99 to 74, Push-T from 47 to 23, and Cube from 59 to 49.
- Adding that route to the plain model (values unchanged) raises FourRoom from 66 to 95, which recovers 90% of the increase in tasks solved that the residual predictor gives over plain in FourRoom. It does not help in Push-T or Cube.
- Erasing the kept changes (route unchanged) lowers FourRoom from 99 to 85 and Cube from 59 to 41.

Under the cross-entropy method (CEM), which is a planner with no gradient, the residual predictor still solves more tasks than plain in FourRoom (Section 7.2).
Over the three training seeds, the increase in tasks solved from plain to residual is +46.0 points under CEM and +32.7 points under gradient descent.
This result means that the copy also helps through a route other than the gradient.
The extended appendix gives the values of each training seed (at training seed 42, the plain model solves 22 and the residual model solves 72) and the prediction that I filed before the runs, which fails.
Note that the CEM test covers FourRoom only, and that one of its residual runs is partial.

The extended appendix tests whether dynamics realism still matters once the planner's objective is a learned goal distance (QRL, T2G).
Two filed predictions are not confirmed. The third test fails its filed rule, as the residual-only model with a head is above plain with the same head only in FourRoom at far goals with T2G (one cell of this test is pending).

## How do I reproduce each result?

The following table maps each figure, table and main claim of the report to its code, its jobs, and the script that computes or draws it.
The numbers in parentheses are sections of the submitted report (`report/main.pdf`), and a letter is one of its appendices.
The extended appendix and the long Agent Log are parts of the extended report (`report/report_full.pdf`).
Paths in the "Jobs" column are relative to `jobs/`, unless they start with another top-level folder.
A file named `*_prediction_*.md` was filed before its run.
Figure scripts without a folder are in `report/scripts/`.

| Figure, table or claim | Code | Jobs, predictions and outputs | Analysis or figure script |
|---|---|---|---|
| Figure 1: the two predictor forms | none | none | `make_figures_extra.py` (drawn, no input) |
| Figure 2: kept share of an off-data change, levels 1 to 3 (3, 5.1) | `jobs/04_problem/collapse_dec10.py` | `04_problem/collapse_dec10.sbatch`, `04_problem/collapse_prediction_dec10.md`, `04_problem/collapse_dec10_<env>_{l1,up}.json` | `jobs/04_problem/collapse_dec10_table.py`. The figure script is `make_figure_keep_by_level.py`, which reads `report/data/keep_by_level.json`. The dashed line of the figure is the share kept on pairs of real segments (next row), which the script copies to `report/data/keep_on_real_pairs.json` |
| Share kept on pairs of real segments (3, 5.1, and the dashed line of Figure 2) | `jobs/04_problem/forward_share_truth_dec10.py`. For Push-T, `jobs/04_problem/forward_share_truth_dec22_nz.py`, which is a copy that leaves out the pairs with two equal start states, as the median of the first script is undefined there | `04_problem/fshare.sbatch`, `04_problem/fshare_nz.sbatch`, `04_problem/forward_share_truth_prediction_dec10.md`, `04_problem/forward_share_truth_dec10_<env>.json`, `04_problem/forward_share_truth_dec22_nz_<env>.json` | The values are read from the JSON files |
| Planning logs: reversed plans, subgoals reached, distance from the data (3, 5.1, 5.2, with further measures in the extended appendix) | `jobs/04_problem/hijack/hijack_run.py` | `04_problem/hijack/hijack_both.sbatch`, `04_problem/hijack/final.sbatch`, `04_problem/hijack/reach_q.sbatch`, `04_problem/hijack_prediction_dec9.md`. The tables are in `04_problem/hijack/tables/` | `hijack_analyze.py`, `paired.py`, `reach_q.py` and `forget_analyze.py`, all in `jobs/04_problem/hijack/` |
| Predicted and real progress of plain over the 50 AntMaze tasks (3) | none | The planner log `results/diag/ambition_l2/l2o_fixed2_fd2_p42.jsonl` on NYU Torch. The output is `jobs/04_problem/predicted_vs_real_progress.json` | `jobs/04_problem/predicted_vs_real_progress.py` |
| Figures 3 and 4: the failures in one AntMaze task and the paths in a second task (3, B) | `scripts/demo_video/run_demo.py`, `scripts/demo_video/failure_scan.py`, `scripts/demo_video/render_video.py`, `scripts/demo_video/render_v3.py`, `scripts/demo_video/check_render.py` | `scripts/demo_video/README.md`, `scripts/demo_video/RULE_failure_task.md`, `scripts/demo_video/failure_scan_per_task.csv` | `make_figures_extra.py`, from four stills of the rendered videos, which are not in the repository |
| Figure 5a: extra move of a scaled latent action (3, 5.1) | `h_jepa/diag_anchor_k.py` | `05_method/anchor_k.sbatch`. The outputs are in `report/data/anchor_k_<env>.json` | `make_figure_properties.py`, which `make_figures.py` also runs |
| Figure 5b: kept share at push 0.25 (5.1) | `h_jepa/diag_why.py` | `05_method/why.sbatch`, `05_method/why_prediction_dec6.md` | `jobs/05_method/why_table_dec6.py`. The figure script is `make_figure_properties.py` |
| Figure 9: open-loop error (7.2, B.1, with the values in the extended appendix) | `h_jepa/diag_compose2.py` | `05_method/compose2.sbatch`. The output is in `report/data/compose2.json` | `make_figures_extra.py` |
| Figure 6a and the H-JEPA rows of Table 1: tasks solved at standard goals (6.1, B, with Scene at 80-step goals in the extended appendix) | `h_jepa/train_l3.py`, `h_jepa/eval.py`, and the configs `h_jepa/config/eval/*_l2_seg.yaml` and `h_jepa/config/eval/scene_l2_seg_o80.yaml` | `06_results/launch_l2_arm.sh`, `06_results/launch_fixed_resid.sh`, `scripts/slurm_nyu/l3_train.sbatch`, `scripts/slurm_nyu/eval_with_twin.sbatch`, `06_results/bursting/reacher/` (Reacher) | `make_figures.py` (panel (a) holds values typed into the script with their source) |
| Compute comparison with ID-WM (extended appendix) | `baselines/idwm/`, `jobs/06_results/compute/flops_pusht_resid.py` | `baselines/idwm/kit/jobs/`, `06_results/compute/flops.sbatch`, `06_results/compute/flops_pusht_resid.json` | `jobs/06_results/compute/plot_scatter.py` |
| Single-level rows of Table 1 (6.3, B, with the figure and the table by environment in the extended appendix) | `h_jepa/main_hjepa.py`, `h_jepa/hjepa_utils.py` | `06_results/bursting/lower/`, `06_results/bursting/hard/`, `06_results/bursting/ant/`, `06_results/bursting/reacher/`, `06_results/bursting/hier/` (training seeds 43 and 44). The values are in `report/data/lower_level_dec9.json` | `make_figures.py`, or `make_figure_single_level.py` for the figure of the extended appendix alone |
| Figure 6b: far goals (6.2, with six and nine cells in AntMaze in the extended appendix) | config `h_jepa/config/eval/ant_l2_seg_d5.yaml` | `06_results/far_tasks_gen.sbatch`, `06_results/ant_far_tasks.sbatch`, `06_results/ood/`, `06_results/bursting/antood/`, `06_results/bursting/hier/jobs/hier_common.sh` (the far-goal settings) | `make_figures.py` (reads the result trees and writes `report/data/far_goals.json`) |
| Residual lower level (extended appendix) | the `+level1.factored` overrides in `h_jepa/hjepa_utils.py` | `06_results/bursting/lower/`, `06_results/bursting/hier/`, `06_results/pack_eval_rlb_dec14.sbatch` | `report/CLAIM_AUDIT.md` gives the source of each value |
| Other planners on Push-T (8, with Table 5 in Appendix C.3) | `baselines/lewam_port/eval_lewam_on_hjepa_tasks.py`, `baselines/lewam_port/check_splits.py` | `06_results/bursting/lewam/jobs/cem_torch_cpu.sbatch`, `06_results/bursting/lewam/README_FIRST.txt` | `report/CLAIM_AUDIT.md` gives the source of each value |
| Figure 8, Table 2 and Table 3: four published remedies applied to the plain top level, at standard goals and at far goals (4, 8, C.1) | `h_jepa/awm.py`, `h_jepa/acid.py`, `h_jepa/fit_acid_idm.py`, `h_jepa/grasp.py`, `h_jepa/skillvae.py`. The hooks in `h_jepa/train_l3.py`, `h_jepa/models/jepa.py` and `h_jepa/hierarchical_solver.py` are off by default | `06_results/remedies/`, with the settings in `docs/baselines_spec_dec22.md`, the predictions in `docs/baselines_prediction_dec22.md` and the differences from the papers in `docs/baselines_differences_dec22.md` | `baselines_table.py --tex` reads the result files of planner seeds 42, 43 and 44. At standard goals it reads NYU Torch first and the copy of the Cloud Bursting results second, and at far goals it reads NYU Torch only. It writes `report/data/baselines_dec22.json` and the table rows in `report/tables/`. `make_figure_remedies.py` draws the eight panels of Figure 8 from the JSON file |
| Time of one planning call with each remedy (4) | none | The planner records of the runs in `06_results/remedies/` | `jobs/06_results/remedies/planner_cost.py` prints the time of one level-2 planning call for plain and for each remedy, and it writes `report/data/planner_cost_dec22.json` |
| Checks of each finished run of a remedy (A.3) | none | none | `jobs/06_results/remedies/check_cells.py` prints the counts of planner seeds and of saved tasks, the planner records, the difference between the saved config and the config of plain, and the log line of the active remedy. It prints no success value |
| Figure 7: causal tests (7.1) | `ZSNAP_MODE` in `h_jepa/models/jepa.py`, `h_jepa/dump_manpool.py` | `07_mechanism/launch_erase_envs.sh`, `06_results/cpu_eval_wp.sbatch`, `07_mechanism/manpool.sbatch`, `07_mechanism/zsnap_prediction_dec6.md` | `jobs/07_mechanism/zsnap_table_dec6.py`. The figure script is `make_figures.py`, which writes `report/data/causal.json` |
| CEM at the top level (7.2, with the values by training seed and the filed prediction in the extended appendix) | configs `h_jepa/config/eval/*_l2_seg_cem2.yaml`, `jobs/07_mechanism/cem_eval_wrap.py` | `07_mechanism/cpu_eval_cem.sbatch`, `07_mechanism/cem2_feeder.sh`, `07_mechanism/cem_resid_prediction_dec8.md` | `jobs/07_mechanism/cem2_table.py`, whose output of 18 Dec is `report/data/cem2_table_dec18.txt` |
| Transplant test (7.2, with the table in the extended appendix) | `jobs/07_mechanism/transplant_dec9.py` | `07_mechanism/transplant_dec9.sbatch`, `07_mechanism/transplant_prediction_dec9.md` | `jobs/07_mechanism/transplant_table_dec9.py`, whose output is `jobs/07_mechanism/transplant_table_dec9_out.txt` |
| Properties against success across models (7, with the figure in the extended appendix) | `jobs/07_mechanism/fws_corr_dec9.py` | `07_mechanism/fwdshare_corr.sbatch`, `07_mechanism/fws_arms/`, `07_mechanism/fwdshare_corr_expect_dec9.md`. The output is in `report/data/fws_corr_dec9.json` | `make_figures.py` |
| Bound on the latent actions of plain (long Agent Log) | `action_clip_sigma` in `stable_worldmodel/solver/gd.py` | `07_mechanism/launch_clip.sh`, `07_mechanism/causal1_notes.txt` | `jobs/07_mechanism/clip_table.py` |
| Exploitation gap (extended appendix) | `HJEPA_WPLOG_ALL` in `h_jepa/hierarchical_solver.py` | `08_learned_distance/exploit_gap/gpu_eval.sbatch`, `08_learned_distance/exploit_gap/head_cpu.sbatch`, `08_learned_distance/exploit_gap_prediction_dec15.md`. The result is in `08_learned_distance/exploit_gap/result.json` | `jobs/08_learned_distance/exploit_gap/exploit_gap.py` |
| QRL on plain, and QRL heads on reduced data (extended appendix) | `baselines/distance/`, `baselines/distance_t2g/` | `08_learned_distance/pack_eval_dc_dec13.sbatch`, `08_learned_distance/t2g/cov_train.sbatch`, `08_learned_distance/t2g/submit_cov.sh`, `08_learned_distance/distbase_prediction_dec11.md`, `08_learned_distance/t2g_both_prediction_dec13.md` | `coverage_cells.py`, whose output is `report/data/coverage_cells.txt` |
| Residual-only model with a learned distance (extended appendix, where one cell is pending) | `baselines/distance_t2g/` | `08_learned_distance/bm16/rh_worker.sbatch`, `08_learned_distance/bm16/rh_cpu.sbatch`, `08_learned_distance/bm16/rh_qrl_cpu.sbatch`, `08_learned_distance/bm16/rh_units.txt`, `08_learned_distance/resid_heads_prediction_dec17.md` | `jobs/08_learned_distance/bm16/rh_table.py` writes `jobs/08_learned_distance/bm16/resid_heads.md`, and `jobs/08_learned_distance/bm16/paired.py` gives the paired intervals |
| Rendering bug in CPU evaluations (A.2) | `jobs/00_setup/osm_agree.py` | `00_setup/osmesa_chunk_fix_proposal.md` | none |
| Hand checks of the main comparison and of the remedies (A.3) | none | none | `scripts/hand_checks.sh` prints six read-only checks. It writes no file, submits no job and loads no model |

Each prediction was filed before its run, and most prediction files also record the verdict below the prediction.
Note that the following launch lines are not in a file: (1) the block, add and carry runs, which use `jobs/06_results/cpu_eval_wp.sbatch` with another `ZSNAP_MODE`, (2) the plain arm at training seeds 43 and 44, whose recipe is in `jobs/06_results/bursting/hier/jobs/hier_common.sh`, and (3) the far-goal evaluations on Torch (FourRoom three doors, AntMaze five cells).

### How do I rebuild the report?

- `report/README.md` gives the build command, the script behind each figure and the inputs of each script.
- The figure scripts read the result trees under `$HJEPA_HOME/results` and the small files in `report/data/`.
- The committed figures allow the report to build without the result trees.

## Code walkthrough

I suggest that a grader read the following files in this order.
`docs/WALKTHROUGH.md` gives the line numbers and more detail.

1. `h_jepa/models/jepa.py`. The residual predictor is one line in `JEPA.factored_combine` (line 298, mode `resid`). The causal tests are in `JEPA.rollout` (lines 661 to 683).
2. `h_jepa/train_l3.py`. This is the training entry point of the top level. The flags `--factored_mode` and `--factored_lambda` set the residual predictor (lines 590 and 591).
3. `h_jepa/make_forced_dur.py`. It makes the evaluation twin, which holds the planned segment length at 2.
4. `h_jepa/eval.py` and `h_jepa/planning_eval.py`. They load a checkpoint and a fixed task file, plan, and write `metrics.yaml`.
5. `h_jepa/hierarchical_solver.py`. It plans the top level first and gives the first planned state to level 1 as a subgoal. It also holds the cost and the `DISTCOST` hook.
6. `stable_worldmodel/solver/gd.py`. This is the gradient planner over latent actions, with its clip box and the bound `action_clip_sigma`.
7. `jobs/04_problem/collapse_dec10.py` and `jobs/04_problem/hijack/hijack_analyze.py`. They compute the kept share and the measures of the planning logs (Sections 3 and 5).
8. `report/scripts/make_figures.py`. It draws Figures 5, 6 and 7 and two figures of the extended appendix from the result trees and the files in `report/data/`.

## How do I set up the environment?

`ENV.md` gives the Python version, the main packages and the install command. `requirements.txt` is the full pinned list.
The data are the datasets and task files of the H-JEPA authors (see `docs/HJEPA_upstream.md`). Set `HJEPA_HOME` to the data and checkpoint folder.

## How do I train and evaluate?

I train level 2 on the cached states of a frozen level 1.
The residual arm is the following call, and the plain arm is the same call without the two `--factored` flags (`jobs/06_results/launch_l2_arm.sh`, `jobs/06_results/launch_fixed_resid.sh`).

    cd h_jepa
    python train_l3.py --name fourroom_l2o_fact_fixed2_resid --seed 42 --mode fixed --stride 2 \
      --factored_lambda 0 --factored_mode resid --level 2 --config fourroom_hjepa_l2_seg \
      --pretrained <level-1 ckpt> --cache <train cache> --val_cache <val cache> --out_root <ckpt dir>
    python make_forced_dur.py fourroom_l2o_fact_fixed2_resid fourroom_l2o_fact_fixed2_resid_fd2 2

The second command writes the evaluation twin, which holds the planned segment length at 2.
I evaluate the twin with the gradient planner (`scripts/slurm_nyu/eval_with_twin.sbatch`, or `jobs/06_results/cpu_eval_wp.sbatch` on CPU nodes).

    python eval.py --config-name fourroom_l2_seg policy=<twin ckpt> seed=42 output.dir=<out dir>

An intervention is the same evaluation with two variables set, for example `ZSNAP=<pool file> ZSNAP_MODE=idcut`.
I train and evaluate a single-level model with `jobs/06_results/bursting/lower/b_lower.sbatch` and `jobs/06_results/bursting/lower/b_lower_eval.sbatch`.
Note that the job scripts keep the absolute paths of my cluster.

## Where does the method live in the code?

- The residual predictor is one line, which is `h_jepa/models/jepa.py:298` in `JEPA.factored_combine` (mode `resid`).
- The top level is trained by `h_jepa/train_l3.py` with `--factored_lambda 0 --factored_mode resid` (flags at lines 590 and 591, set on the model at lines 681 to 683).
- A residual lower level uses the overrides `+level1.factored.mode=resid +level1.factored.lam=0` of the joint trainer (`h_jepa/hjepa_utils.py`, lines 389 to 392, as `jobs/06_results/bursting/lower/common.sh` sets them).
- The interventions are the variables `ZSNAP` and `ZSNAP_MODE` in `JEPA.rollout` (`h_jepa/models/jepa.py`, lines 661 to 683): `idcut` blocks the route, `idadd` adds it to plain, `erase` erases the kept changes, and `carry` carries a departure by value.
- The pool of real states for `erase` and `carry` comes from `h_jepa/dump_manpool.py`.
- The bound on latent actions is `action_clip_sigma` in `stable_worldmodel/solver/gd.py` (line 45).
- The learned goal distance enters the top-level cost through the `DISTCOST` variables in `h_jepa/hierarchical_solver.py` (lines 828 to 845).

All hooks are off unless their variable is set.
`docs/WALKTHROUGH.md` follows one training step and one planning call through these files.

## Which seeds do I use?

- AntMaze, FourRoom, Push-T and Cube use training seeds 42, 43 and 44 and planner seeds 42, 43 and 44.
- Scene, Reacher and the far goals use one training seed.
- The causal tests use one planner seed (42) and three training seeds.
- A training seed other than 42 is set by `TRAIN_SEED` (`h_jepa/train_l3.py:609`), and its run name ends in `_ts43` or `_ts44`.

## What is pending?

One residual-only cell with a learned distance is pending, which is residual + T2G in FourRoom at standard goals at planner seeds 43 and 44 (extended appendix). The other 34 of the 36 evaluation runs of this test are complete.
Every run of the main comparison with the published remedies (Section 8) has finished. The last one was Skill-JEPA in Reacher, which solves 97.3% (planner seeds 98/98/96). Some check rows of Table 2 still hold runs that are marked n.f.
The following are not run and not queued: (1) CEM in Push-T and Cube and the rest of FourRoom at training seed 44, and (2) training seeds 43 and 44 for the Push-T and Cube cells of the table of the residual lower level (extended appendix).
The report does not give the kept share and the extra move of the single-level models (Section 10).

## What is the diff against the released H-JEPA code?

The authors' last commit is `840e76b`.
The command `git diff 840e76b -- h_jepa stable_worldmodel` shows every change that I made to their code.

## What does this project share with my DL project?

The two projects share (1) the code base, (2) the environments, and (3) the evaluation harness.
The contribution of this project is (1) the residual predictor, (2) its causal tests, and (3) the account of why it helps.
The length loss (variable-length training of the top level) is the contribution of my Deep Learning project.
It appears here in Section 6.2 (Figure 6b, and the last two rows of Table 1 in Appendix B), in the row of Figure 8, of Table 2 and of Table 3 that adds it to the residual predictor, and as context in tables of the extended appendix.

## History and credit

The base is the H-JEPA code of its authors, https://github.com/kevinghst/H-JEPA (MIT license).
Their README is kept as `docs/HJEPA_upstream.md`, and their commits come first in the history.
My commits up to the 10 November snapshot follow with their original dates.
I committed the later work from 8 December onward, and each of those messages names the work or the result that its files support.
No commit date is changed.

## Agent track

This project is on the Agent track.
I used Claude Code for code, experiments and analysis.
The Agent Log is Appendix A of the report.
It states (1) what the tool did, (2) where it failed, and (3) how the results were verified.
The extended report holds the long form of the Agent Log (`report/agent_log_full.tex`), with the full list of the failures and the checks.
