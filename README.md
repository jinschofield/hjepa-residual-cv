# The residual predictor for planning in a hierarchical visual world model (CSCI-GA 2271, Agent track)

This repository holds (1) the code, (2) the job scripts, and (3) the report of my Computer Vision course project.
The deliverables are the following.
- `report/main.pdf` is the report. Its Appendix A is the Agent Log, and its Appendix B is the Graveyard of Ideas. All numbers in this file come from it.
- `report/CLAIM_AUDIT.md` traces the numbers of the report to their result files.
- `docs/WALKTHROUGH.md` is a reading order through the code, with line numbers.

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

It is also not more accurate in open-loop prediction (Appendix F).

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

## Which script makes each result?

The following table maps each result of the report to its code, its job scripts and its filed prediction or table.
The numbers in parentheses are sections of the report, and a letter is an appendix.
Paths without a folder are in `jobs/torch/`.

| Result | Code | Jobs, predictions and tables |
|---|---|---|
| Keep share of an off-data change, levels 1 to 3 (4, 5.1) | `collapse_dec10.py` | `collapse_dec10.sbatch`, `collapse_dec10_table.py`, `collapse_prediction_dec10.md`, `collapse_dec10_<env>_{l1,up}.json` |
| Share kept on pairs of real segments (4, 5.1) | `forward_share_truth_dec10.py` | `fshare.sbatch`, `forward_share_truth_prediction_dec10.md`, `forward_share_truth_dec10_<env>.json` |
| Planning logs: reversed plans, subgoals reached, distance from the data (4, 5.1, 5.2, I) | `hijack/hijack_run.py`, `hijack/hijack_analyze.py`, `hijack/paired.py`, `hijack/reach_q.py`, `hijack/forget_analyze.py` | `hijack/hijack_both.sbatch`, `hijack/final.sbatch`, `hijack/reach_q.sbatch`, `hijack_prediction_dec9.md`, `hijack/tables/` |
| One AntMaze task, Figure 2 (4) | `scripts/demo_video/run_demo.py`, `scripts/demo_video/render_v3.py`, `scripts/demo_video/check_render.py` | `scripts/demo_video/README.md`, `scripts/demo_video/RULE_failure_task.md` |
| Extra move of a scaled latent action, Figures 3a and 8 (5.1) | `h_jepa/diag_anchor_k.py` | `anchor_k.sbatch`, `report/data/anchor_k_<env>.json` |
| Keep share at push 0.25, Figure 3b (5.1) | `h_jepa/diag_why.py` | `why.sbatch`, `why_table_dec6.py`, `why_prediction_dec6.md` |
| Tasks solved at standard goals, Figure 4a (6.1) | `h_jepa/train_l3.py`, `h_jepa/eval.py`, configs `h_jepa/config/eval/*_l2_seg.yaml` and `h_jepa/config/eval/scene_l2_seg_o80.yaml` | `launch_l2_arm.sh`, `launch_fixed_resid.sh`, `scripts/slurm_nyu/l3_train.sbatch`, `scripts/slurm_nyu/eval_with_twin.sbatch`, `jobs/06_results/bursting/reacher/` (Reacher) |
| Compute comparison with ID-WM (6.1, G.1) | `baselines/idwm/`, `compute/plot_scatter.py`, `compute/flops_pusht_resid.py` | `baselines/idwm/kit/jobs/`, `compute/flops.sbatch`, `compute/flops_pusht_resid.json` |
| Single-level models, Figure 7 and Table 8 (6.2, I) | `h_jepa/main_hjepa.py`, `h_jepa/hjepa_utils.py` | `jobs/06_results/bursting/lower/`, `jobs/06_results/bursting/hard/`, `jobs/06_results/bursting/ant/`, `jobs/06_results/bursting/reacher/`, `jobs/06_results/bursting/hier/` (training seeds 43 and 44), `report/data/lower_level_dec9.json` |
| Far goals, Figure 4b (6.3, I) | config `h_jepa/config/eval/ant_l2_seg_d5.yaml` | `far_tasks_gen.sbatch`, `ant_far_tasks.sbatch`, `jobs/06_results/bursting/antood/`, `jobs/06_results/bursting/hier/jobs/hier_common.sh` (the far-goal settings) |
| Residual lower level, Table 10 (6.4, I) | the `+level1.factored` overrides in `h_jepa/hjepa_utils.py` | `jobs/06_results/bursting/lower/`, `jobs/06_results/bursting/hier/`, `pack_eval_rlb_dec14.sbatch` |
| Other planners on Push-T, Table 3 (6.5, G) | `baselines/lewam_port/eval_lewam_on_hjepa_tasks.py`, `baselines/lewam_port/check_splits.py` | `jobs/06_results/bursting/lewam/jobs/cem_torch_cpu.sbatch`, `jobs/06_results/bursting/lewam/README_FIRST.txt` |
| Properties against success, Figure 6 (7, E) | `fws_corr_dec9.py` | `fwdshare_corr.sbatch`, `fws_arms/`, `fwdshare_corr_expect_dec9.md`, `report/data/fws_corr_dec9.json` |
| Causal tests, Figure 5 (7.1) | `ZSNAP_MODE` in `h_jepa/models/jepa.py`, `h_jepa/dump_manpool.py` | `launch_erase_envs.sh`, `cpu_eval_wp.sbatch`, `manpool.sbatch`, `zsnap_table_dec6.py`, `zsnap_prediction_dec6.md` |
| Bound on the latent actions of plain (A, B) | `action_clip_sigma` in `stable_worldmodel/solver/gd.py` | `launch_clip.sh`, `clip_table.py`, `causal1_notes.txt` |
| CEM at the top level, Table 9 (7.2, I) | configs `h_jepa/config/eval/*_l2_seg_cem2.yaml`, `cem_eval_wrap.py` | `cpu_eval_cem.sbatch`, `cem2_feeder.sh`, `cem2_table.py`, `cem_resid_prediction_dec8.md`, `report/data/cem2_table_dec18.txt` |
| Transplant test, Table 2 (7.2, D) | `transplant_dec9.py` | `transplant_dec9.sbatch`, `transplant_table_dec9.py`, `transplant_table_dec9_out.txt`, `transplant_prediction_dec9.md` |
| Open-loop error, Figure 9 (F) | `h_jepa/diag_compose2.py` | `compose2.sbatch`, `report/data/compose2.json` |
| Exploitation gap (8, H.1) | `HJEPA_WPLOG_ALL` in `h_jepa/hierarchical_solver.py`, `exploit_gap/exploit_gap.py` | `exploit_gap/gpu_eval.sbatch`, `exploit_gap/head_cpu.sbatch`, `exploit_gap/result.json`, `exploit_gap_prediction_dec15.md` |
| QRL on plain, and QRL heads on reduced data, Table 4 (8, H.2) | `baselines/distance/`, `baselines/distance_t2g/`, `report/scripts/coverage_cells.py` | `pack_eval_dc_dec13.sbatch`, `t2g/cov_train.sbatch`, `t2g/submit_cov.sh`, `distbase_prediction_dec11.md`, `t2g_both_prediction_dec13.md`, `report/data/coverage_cells.txt` |
| Residual-only model with a learned distance, Tables 5 to 7 (8, H.3; one cell pending) | `baselines/distance_t2g/` | `bm16/rh_worker.sbatch`, `bm16/rh_cpu.sbatch`, `bm16/rh_qrl_cpu.sbatch`, `bm16/rh_units.txt`, `bm16/resid_heads.md`, `resid_heads_prediction_dec17.md` |
| Rendering bug in CPU evaluations (A.2) | `osm_agree.py` | `osmesa_chunk_fix_proposal.md` |

Each prediction was filed before its run, and most prediction files also record the verdict below the prediction.
Note that the following launch lines are not in a file: (1) the block, add and carry runs, which use `jobs/06_results/cpu_eval_wp.sbatch` with another `ZSNAP_MODE`, (2) the plain arm at training seeds 43 and 44, whose recipe is in `jobs/06_results/bursting/hier/jobs/hier_common.sh`, and (3) the far-goal evaluations on Torch (FourRoom three doors, AntMaze five cells).

## How do I reproduce the report?

`report/README.md` gives the build command, the script behind each figure and the inputs of each script.
The figure scripts read the result trees under `$HJEPA_HOME/results` and the small files in `report/data/`.

## Which seeds do I use?

- AntMaze, FourRoom, Push-T and Cube use training seeds 42, 43 and 44 and planner seeds 42, 43 and 44.
- Scene, Reacher and the far goals use one training seed.
- The causal tests use one planner seed (42) and three training seeds.
- A training seed other than 42 is set by `TRAIN_SEED` (`h_jepa/train_l3.py:600`), and its run name ends in `_ts43` or `_ts44`.

## What is pending?

One residual-only cell with a learned distance is pending: residual + T2G in FourRoom at standard goals, planner seeds 43 and 44 (Appendix H.3). The other 34 of the 36 evaluation runs are complete.
The following are not run and not queued: (1) CEM in Push-T and Cube and the rest of FourRoom at training seed 44, (2) the keep share and the extra move in the single-level models, and (3) training seeds 43 and 44 for the Push-T and Cube cells of Table 10.

## What is the diff against the released H-JEPA code?

The authors' last commit is `840e76b`.
The command `git diff 840e76b -- h_jepa stable_worldmodel` shows every change that I made to their code.

## What does this project share with my DL project?

The two projects share (1) the code base, (2) the environments, and (3) the evaluation harness.
The contribution of this project is (1) the residual predictor, (2) its causal tests, and (3) the account of why it helps.
The length loss (variable-length training of the top level) is the contribution of my Deep Learning project.
It appears here only in the far-goal recipe and as context in the tables of Appendices H and I.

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
