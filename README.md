# The residual predictor for planning in a hierarchical visual world model (CSCI-GA 2271, Agent track)

This repository holds the code, the job scripts and the report of my Computer Vision course project.
The project studies the top level of H-JEPA, a hierarchical JEPA world model that is trained from pixels and plans by gradient descent over latent actions.
The planner moves its imagined states off the data, and the plain top level almost erases such a change.
I replace the plain predictor with a residual predictor, which outputs the change of the state, and I test why this helps the planner.
All numbers in this file come from the report (`report/main.pdf`).

## Where is everything?

| Folder or file | What it holds |
|---|---|
| `report/` | The report (`main.pdf`, `main.tex`), its appendices, its figures, the scripts that draw them (`report/scripts/`), the small data files that they read (`report/data/`) and the claim audit (`CLAIM_AUDIT.md`) |
| `h_jepa/` | The H-JEPA code of its authors, with my changes: the residual predictor, the planner hooks, the diagnostics (`diag_*.py`) and the four published remedies that serve as baselines (`awm.py`, `acid.py` with `fit_acid_idm.py`, `grasp.py`, `skillvae.py`) |
| `stable_worldmodel/` | The environment and evaluation library that H-JEPA uses, including the gradient planner (`solver/gd.py`) |
| `baselines/` | The learned goal distances (`distance/`: CRL, QRL, HILP; `distance_t2g/`: T2G), the ID-WM re-implementation (`idwm/`) and the LeWAM adapter (`lewam_port/`) |
| `jobs/` | The job scripts, grouped by the section of the report that they serve (see `jobs/README.md`) |
| `scripts/` | The data collection scripts (`scripts/data/`), the basic Slurm scripts for training and evaluation (`scripts/slurm_nyu/`) and the scripts of the AntMaze video behind Figure 4 (`scripts/demo_video/`) |
| `docs/` | A reading order through the code (`WALKTHROUGH.md`), the literature review, the shared bibliography, the settings and the filed predictions of the baseline comparison (`baselines_spec_dec22.md`, `baselines_prediction_dec22.md`), the README of the H-JEPA authors (`HJEPA_upstream.md`) and older notes (`docs/archive/`) |
| `results/` | `fws_corr_dec9.json`, the output of the correlation script of Figure 8 (a copy is in `report/data/`) |
| `logs/archive/` | Logs of early sanity and smoke runs from November. No reported result cites them. |
| `ENV.md`, `requirements.txt`, `pyproject.toml` | The environment |

### What is in each job folder?

| Folder | Section of the report |
|---|---|
| `jobs/00_setup/` | Data and environment checks, and the rendering bug of the Agent Log (Appendix A.2); no reported number |
| `jobs/04_problem/` | Section 4: the keep share, the share kept on real pairs, and the planning logs |
| `jobs/05_method/` | Section 5: the extra move of a scaled latent action, the keep share at push 0.25, and the open-loop error (Appendix E) |
| `jobs/06_results/` | Section 6: training and evaluation of every model, single-level models, far goals, the residual lower level, compute, other planners, and the four published remedies (`remedies/`) |
| `jobs/07_mechanism/` | Section 7: the causal tests, CEM, the transplant test, properties against success, and earlier tests of Appendix A |
| `jobs/08_learned_distance/` | Section 8 and Appendix G: the learned goal distances |
| `jobs/archive/` | Scripts that serve no reported result |

Sections 1 to 3 (introduction, related work and background) need no runs of their own.
Each job folder has a `README.md` that says which figure or claim it produces and on which cluster it ran.

## Which branch holds what?

The repository has one branch, `main`.
It holds everything that this file lists, namely the code, the job scripts, the report and the documents.

## What are the deliverables?

- `report/main.pdf` is the report. The main text ends on page 9, and the references start on the same page.
- Appendix A of the report is the Agent Log (source: `report/agent_log.tex`). Appendices B to I are in `report/appendix.tex`. The file `report/graveyard.tex` is a table of abandoned ideas. It is kept in the repository, and it is not part of the report.
- `report/CLAIM_AUDIT.md` traces the numbers of the report to their result files.
- `docs/WALKTHROUGH.md` is a reading order through the code, with line numbers.
- The repository holds no talk.

## What do I study?

I study the top level of H-JEPA, a hierarchical JEPA world model that is trained from pixels and plans by gradient descent over latent actions.
The planner may choose any latent action inside a box around the training latent actions.
Thus its imagined states leave the training data.
I aim to determine how the top level carries such an off-data change of the state forward, and what this does to planning.
I test six visual environments: AntMaze, FourRoom, Push-T, Cube, Scene and Reacher.

## What is the problem?

The plain top level almost erases an off-data change of the state (Section 4 of the report).
- I define the keep share as the share of a small push of the state that one predicted step keeps. In AntMaze, the plain level 2 keeps 11% and the plain level 1 keeps 38%.
- On pairs of real segments, the plain model keeps differences at the real rate (AntMaze: 59% against a real 58%).
- In the AntMaze planning logs of the plain model, 24% of new plans reverse, and the agent reaches 31% of the subgoals that the plans propose.

I call these failures wishful thinking: moves and progress that exist only in imagination.

## What is the change?

The residual predictor outputs the change of the state, and the model adds the change to a copy of the state.

    plain:     next state = predictor(state, latent action)
    residual:  next state = state + predictor(state, latent action)

The network, the loss, the data and the planner are the same for both.
The residual form is not new (Section 2).
My contribution is the account of why it helps a planner over latent actions.

## What does the residual predictor change?

The residual predictor improves dynamics realism, meaning how the model carries a change of the state forward (Section 5.1).
- In AntMaze, the residual level 2 keeps 81% of an off-data change, whereas the plain level 2 keeps 11%.
- In the AntMaze planning logs, 16% of the plans of the residual model reverse, against 24% for the plain model.

It does not improve plan realism, meaning whether the agent can reach the subgoals that a plan proposes (Section 5.2).
- The agent reaches 24% of the subgoals of the residual model and 31% of the subgoals of the plain model.
- The chosen latent actions of the residual model are farther from the data than those of the plain model.

It is also not more accurate in open-loop prediction (Appendix E).

## What are the results?

The measure is the share of tasks solved (%) on 50 tasks, and a higher value shows better planning.
The following table gives the standard goals (Section 6.1).

| Environment | Plain | Residual | Seeds |
|---|---|---|---|
| AntMaze | 35 | 49 | 3 training x 3 planner |
| FourRoom | 70 | 99 | 3 training x 3 planner (four residual runs are partial) |
| Push-T | 39 | 48 | 3 training x 3 planner |
| Cube | 43 | 56 | 3 training x 3 planner |
| Scene, default goals (20 steps) | 49.3 | 42.0 | 1 training x 3 planner |
| Scene, 80-step goals | 12 | 16 | 1 training x 3 planner |
| Reacher | 97 | 100 | 1 training x 3 planner |

Note that the residual predictor does not help Scene at the default goals, and that the 16 at 80-step goals rests on one planner seed.

The further results are the following.
- A single-level world model with no hierarchy also gains in four of the six environments: FourRoom 15 to 65, Cube 21 to 50, Push-T 37 to 50 and AntMaze 23 to 30 (Section 6.2, training seed 42). Scene is about the same (45 to 48), and Reacher at the hard tolerance does not gain.
- On far goals, the residual predictor is one part of a recipe with the length loss of my Deep Learning project (Section 6.3, training seed 42). At FourRoom three doors, plain / the length loss alone / residual alone / both solve 1.3 / 0.7 / 24 / 68. At AntMaze five cells, they solve 8.7 / 4.7 / 5.3 / 28.7.
- A residual lower level does not add to a residual top level (Section 6.4).

## Why does it help?

My current account has the following three parts (Section 7).
1. In the plain model, a small change in the imagined state is mostly lost after one step.
2. In the plain model, an off-data latent action moves the state too far.
3. Thus realistic plans look slower than they are, and unrealistic plans look faster.

Note that this account was formed after the CEM results were observed.
Its third part predicts that the searches of the residual model choose more realistic latent actions, and Section 5.2 shows that they do not.

I test the account with three interventions at planning time, and no intervention re-trains a model (Section 7.1, planner seed 42, three training seeds).
- Blocking the gradient route of the copy (values unchanged) lowers FourRoom from 99 to 74, Push-T from 47 to 23, and Cube from 59 to 49.
- Adding that route to the plain model (values unchanged) raises FourRoom from 66 to 95, which recovers 90% of the gain. It does not help in Push-T or Cube.
- Erasing the kept changes (route unchanged) lowers FourRoom from 99 to 85 and Cube from 59 to 41.

Under the cross-entropy method (CEM), a planner with no gradient, the gain remains in FourRoom (Section 7.2).
At training seed 42, the plain model solves 22 and the residual model solves 72.
Over the three training seeds, the gain is +46.0 under CEM against +32.7 under gradient descent.
This fails the prediction that I filed before the runs, and thus the gradient route is not the only way the copy helps.
Note that the CEM test covers FourRoom only, and that one of its residual runs is partial.

Section 8 tests whether dynamics realism still matters once the planner's objective is a learned goal distance (QRL, T2G).
Two filed predictions are not confirmed. The third test fails its filed rule: the residual-only model with a head is above plain with the same head only in FourRoom at far goals with T2G (one cell of this test is pending).

## How do I reproduce each result?

The following table maps each figure, table and main claim of the report to its code, its jobs, and the script that computes or draws it.
The numbers in parentheses are sections of the report, and a letter is an appendix.
Paths in the "Jobs" column are relative to `jobs/`, unless they start with another top-level folder.
A file named `*_prediction_*.md` was filed before its run.
Figure scripts without a folder are in `report/scripts/`.

| Figure, table or claim | Code | Jobs, predictions and outputs | Analysis or figure script |
|---|---|---|---|
| Figure 1: the two predictor forms | - | - | `make_figures_extra.py` (drawn, no input) |
| Keep share of an off-data change, levels 1 to 3 (4, 5.1) | `jobs/04_problem/collapse_dec10.py` | `04_problem/collapse_dec10.sbatch`, `04_problem/collapse_prediction_dec10.md`, `04_problem/collapse_dec10_<env>_{l1,up}.json` | `jobs/04_problem/collapse_dec10_table.py` |
| Share kept on pairs of real segments (4, 5.1) | `jobs/04_problem/forward_share_truth_dec10.py` | `04_problem/fshare.sbatch`, `04_problem/forward_share_truth_prediction_dec10.md`, `04_problem/forward_share_truth_dec10_<env>.json` | The values are read from the JSON files |
| Planning logs: reversed plans, subgoals reached, distance from the data (4, 5.1, 5.2, H) | `jobs/04_problem/hijack/hijack_run.py` | `04_problem/hijack/hijack_both.sbatch`, `04_problem/hijack/final.sbatch`, `04_problem/hijack/reach_q.sbatch`, `04_problem/hijack_prediction_dec9.md`; tables in `04_problem/hijack/tables/` | `hijack_analyze.py`, `paired.py`, `reach_q.py` and `forget_analyze.py`, all in `jobs/04_problem/hijack/` |
| Figure 4: one AntMaze task (4) | `scripts/demo_video/run_demo.py`, `scripts/demo_video/render_v3.py`, `scripts/demo_video/check_render.py` | `scripts/demo_video/README.md`, `scripts/demo_video/RULE_failure_task.md` | `make_figures_extra.py`, from the video `demo_task30.mp4`, which is not in the repository |
| Figures 5a and 10: extra move of a scaled latent action (5.1) | `h_jepa/diag_anchor_k.py` | `05_method/anchor_k.sbatch`; outputs in `report/data/anchor_k_<env>.json` | `make_figures.py` (Figure 5), `make_figures_extra.py` (Figure 10) |
| Figure 5b: keep share at push 0.25 (5.1) | `h_jepa/diag_why.py` | `05_method/why.sbatch`, `05_method/why_prediction_dec6.md` | `jobs/05_method/why_table_dec6.py`; figure: `make_figures.py` |
| Figure 11: open-loop error (E) | `h_jepa/diag_compose2.py` | `05_method/compose2.sbatch`; output in `report/data/compose2.json` | `make_figures_extra.py` |
| Figure 6a: tasks solved at standard goals (6.1) | `h_jepa/train_l3.py`, `h_jepa/eval.py`; configs `h_jepa/config/eval/*_l2_seg.yaml` and `h_jepa/config/eval/scene_l2_seg_o80.yaml` | `06_results/launch_l2_arm.sh`, `06_results/launch_fixed_resid.sh`, `scripts/slurm_nyu/l3_train.sbatch`, `scripts/slurm_nyu/eval_with_twin.sbatch`, `06_results/bursting/reacher/` (Reacher) | `make_figures.py` (panel (a) holds values typed into the script with their source) |
| Compute comparison with ID-WM (6.1, F.2) | `baselines/idwm/`, `jobs/06_results/compute/flops_pusht_resid.py` | `baselines/idwm/kit/jobs/`, `06_results/compute/flops.sbatch`, `06_results/compute/flops_pusht_resid.json` | `jobs/06_results/compute/plot_scatter.py` |
| Figure 9 and Table 10: single-level models (6.2, H) | `h_jepa/main_hjepa.py`, `h_jepa/hjepa_utils.py` | `06_results/bursting/lower/`, `06_results/bursting/hard/`, `06_results/bursting/ant/`, `06_results/bursting/reacher/`, `06_results/bursting/hier/` (training seeds 43 and 44); values in `report/data/lower_level_dec9.json` | `make_figures.py`, or `make_figure_single_level.py` for Figure 9 alone |
| Figure 6b: far goals (6.3, H) | config `h_jepa/config/eval/ant_l2_seg_d5.yaml` | `06_results/far_tasks_gen.sbatch`, `06_results/ant_far_tasks.sbatch`, `06_results/ood/`, `06_results/bursting/antood/`, `06_results/bursting/hier/jobs/hier_common.sh` (the far-goal settings) | `make_figures.py` (reads the result trees and writes `report/data/far_goals.json`) |
| Table 12: residual lower level (6.4, H) | the `+level1.factored` overrides in `h_jepa/hjepa_utils.py` | `06_results/bursting/lower/`, `06_results/bursting/hier/`, `06_results/pack_eval_rlb_dec14.sbatch` | `report/CLAIM_AUDIT.md` gives the source of each value |
| Table 2: other planners on Push-T (6.5, F) | `baselines/lewam_port/eval_lewam_on_hjepa_tasks.py`, `baselines/lewam_port/check_splits.py` | `06_results/bursting/lewam/jobs/cem_torch_cpu.sbatch`, `06_results/bursting/lewam/README_FIRST.txt` | `report/CLAIM_AUDIT.md` gives the source of each value |
| Tables 3 and 5: published remedies applied to the plain top level (6.6, F.1) | `h_jepa/awm.py`, `h_jepa/acid.py`, `h_jepa/fit_acid_idm.py`, `h_jepa/grasp.py`, `h_jepa/skillvae.py`; the hooks in `h_jepa/train_l3.py`, `h_jepa/models/jepa.py` and `h_jepa/hierarchical_solver.py` are off by default | `06_results/remedies/`; settings in `docs/baselines_spec_dec22.md`, predictions in `docs/baselines_prediction_dec22.md` | `report/scripts/baselines_table.py --tex` |
| Figure 7: causal tests (7.1) | `ZSNAP_MODE` in `h_jepa/models/jepa.py`, `h_jepa/dump_manpool.py` | `07_mechanism/launch_erase_envs.sh`, `06_results/cpu_eval_wp.sbatch`, `07_mechanism/manpool.sbatch`, `07_mechanism/zsnap_prediction_dec6.md` | `jobs/07_mechanism/zsnap_table_dec6.py`; figure: `make_figures.py` (writes `report/data/causal.json`) |
| Table 11: CEM at the top level (7.2, H) | configs `h_jepa/config/eval/*_l2_seg_cem2.yaml`, `jobs/07_mechanism/cem_eval_wrap.py` | `07_mechanism/cpu_eval_cem.sbatch`, `07_mechanism/cem2_feeder.sh`, `07_mechanism/cem_resid_prediction_dec8.md` | `jobs/07_mechanism/cem2_table.py`; its output of 18 Dec is `report/data/cem2_table_dec18.txt` |
| Table 4: transplant test (7.2, C) | `jobs/07_mechanism/transplant_dec9.py` | `07_mechanism/transplant_dec9.sbatch`, `07_mechanism/transplant_prediction_dec9.md` | `jobs/07_mechanism/transplant_table_dec9.py`; its output is `jobs/07_mechanism/transplant_table_dec9_out.txt` |
| Figure 8: properties against success (7, D) | `jobs/07_mechanism/fws_corr_dec9.py` | `07_mechanism/fwdshare_corr.sbatch`, `07_mechanism/fws_arms/`, `07_mechanism/fwdshare_corr_expect_dec9.md`; output in `report/data/fws_corr_dec9.json` | `make_figures.py` |
| Bound on the latent actions of plain (A) | `action_clip_sigma` in `stable_worldmodel/solver/gd.py` | `07_mechanism/launch_clip.sh`, `07_mechanism/causal1_notes.txt` | `jobs/07_mechanism/clip_table.py` |
| Exploitation gap (8, G.1) | `HJEPA_WPLOG_ALL` in `h_jepa/hierarchical_solver.py` | `08_learned_distance/exploit_gap/gpu_eval.sbatch`, `08_learned_distance/exploit_gap/head_cpu.sbatch`, `08_learned_distance/exploit_gap_prediction_dec15.md`; result in `08_learned_distance/exploit_gap/result.json` | `jobs/08_learned_distance/exploit_gap/exploit_gap.py` |
| Table 6: QRL on plain, and QRL heads on reduced data (8, G.2) | `baselines/distance/`, `baselines/distance_t2g/` | `08_learned_distance/pack_eval_dc_dec13.sbatch`, `08_learned_distance/t2g/cov_train.sbatch`, `08_learned_distance/t2g/submit_cov.sh`, `08_learned_distance/distbase_prediction_dec11.md`, `08_learned_distance/t2g_both_prediction_dec13.md` | `coverage_cells.py`; its output is `report/data/coverage_cells.txt` |
| Tables 7 to 9: residual-only model with a learned distance (8, G.3; one cell pending) | `baselines/distance_t2g/` | `08_learned_distance/bm16/rh_worker.sbatch`, `08_learned_distance/bm16/rh_cpu.sbatch`, `08_learned_distance/bm16/rh_qrl_cpu.sbatch`, `08_learned_distance/bm16/rh_units.txt`, `08_learned_distance/resid_heads_prediction_dec17.md` | `jobs/08_learned_distance/bm16/rh_table.py` writes `jobs/08_learned_distance/bm16/resid_heads.md`; `jobs/08_learned_distance/bm16/paired.py` gives the paired intervals |
| Rendering bug in CPU evaluations (A.2) | `jobs/00_setup/osm_agree.py` | `00_setup/osmesa_chunk_fix_proposal.md` | - |

Each prediction was filed before its run, and most prediction files also record the verdict below the prediction.
Note that the following launch lines are not in a file: (1) the block, add and carry runs, which use `jobs/06_results/cpu_eval_wp.sbatch` with another `ZSNAP_MODE`, (2) the plain arm at training seeds 43 and 44, whose recipe is in `jobs/06_results/bursting/hier/jobs/hier_common.sh`, and (3) the far-goal evaluations on Torch (FourRoom three doors, AntMaze five cells).

### How do I rebuild the report?

- `report/README.md` gives the build command, the script behind each figure and the inputs of each script.
- The figure scripts read the result trees under `$HJEPA_HOME/results` and the small files in `report/data/`.
- The committed figures allow the report to build without the result trees.

## Code walkthrough

I suggest that a grader read the following files in this order.
`docs/WALKTHROUGH.md` gives the line numbers and more detail.

1. `h_jepa/models/jepa.py`. The residual predictor is one line in `JEPA.factored_combine` (line 297, mode `resid`). The causal tests are in `JEPA.rollout` (lines 660 to 682).
2. `h_jepa/train_l3.py`. This is the training entry point of the top level. The flags `--factored_mode` and `--factored_lambda` set the residual predictor (lines 581 and 582).
3. `h_jepa/make_forced_dur.py`. It makes the evaluation twin, which holds the planned segment length at 2.
4. `h_jepa/eval.py` and `h_jepa/planning_eval.py`. They load a checkpoint and a fixed task file, plan, and write `metrics.yaml`.
5. `h_jepa/hierarchical_solver.py`. It plans the top level first and gives the first planned state to level 1 as a subgoal. It also holds the cost and the `DISTCOST` hook.
6. `stable_worldmodel/solver/gd.py`. This is the gradient planner over latent actions, with its clip box and the bound `action_clip_sigma`.
7. `jobs/04_problem/collapse_dec10.py` and `jobs/04_problem/hijack/hijack_analyze.py`. They compute the keep share and the measures of the planning logs (Sections 4 and 5).
8. `report/scripts/make_figures.py`. It draws Figures 5 to 9 from the result trees and the files in `report/data/`.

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

- The residual predictor is one line: `h_jepa/models/jepa.py:297`, in `JEPA.factored_combine` (mode `resid`).
- The top level is trained by `h_jepa/train_l3.py` with `--factored_lambda 0 --factored_mode resid` (flags at lines 581 and 582, set on the model at lines 672 to 674).
- A residual lower level uses the overrides `+level1.factored.mode=resid +level1.factored.lam=0` of the joint trainer (`h_jepa/hjepa_utils.py`, lines 389 to 392; see `jobs/06_results/bursting/lower/common.sh`).
- The interventions are the variables `ZSNAP` and `ZSNAP_MODE` in `JEPA.rollout` (`h_jepa/models/jepa.py`, lines 660 to 682): `idcut` blocks the route, `idadd` adds it to plain, `erase` erases the kept changes, and `carry` carries a departure by value.
- The pool of real states for `erase` and `carry` comes from `h_jepa/dump_manpool.py`.
- The bound on latent actions is `action_clip_sigma` in `stable_worldmodel/solver/gd.py` (line 45).
- The learned goal distance enters the top-level cost through the `DISTCOST` variables in `h_jepa/hierarchical_solver.py` (lines 820 to 837).

All hooks are off unless their variable is set.
`docs/WALKTHROUGH.md` follows one training step and one planning call through these files.

## Which seeds do I use?

- AntMaze, FourRoom, Push-T and Cube use training seeds 42, 43 and 44 and planner seeds 42, 43 and 44.
- Scene, Reacher and the far goals use one training seed.
- The causal tests use one planner seed (42) and three training seeds.
- A training seed other than 42 is set by `TRAIN_SEED` (`h_jepa/train_l3.py:600`), and its run name ends in `_ts43` or `_ts44`.

## What is pending?

One residual-only cell with a learned distance is pending: residual + T2G in FourRoom at standard goals, planner seeds 43 and 44 (Appendix G.3). The other 34 of the 36 evaluation runs are complete.
The following are not run and not queued: (1) CEM in Push-T and Cube and the rest of FourRoom at training seed 44, (2) the keep share and the extra move in the single-level models, and (3) training seeds 43 and 44 for the Push-T and Cube cells of Table 12.

## What is the diff against the released H-JEPA code?

The authors' last commit is `840e76b`.
The command `git diff 840e76b -- h_jepa stable_worldmodel` shows every change that I made to their code.

## What does this project share with my DL project?

The two projects share (1) the code base, (2) the environments, and (3) the evaluation harness.
The contribution of this project is (1) the residual predictor, (2) its causal tests, and (3) the account of why it helps.
The length loss (variable-length training of the top level) is the contribution of my Deep Learning project.
It appears here only in the far-goal recipe and as context in the tables of Appendices G and H.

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
