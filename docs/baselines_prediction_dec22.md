# Filed prediction: four published remedies as baselines (written 22 Dec 2026, 13:03 EST, before any of these runs started)

History of this file. At 12:45 I submitted two other arms (the authors' inverse-dynamics term with SIGReg on the latent action, and SVReg). The author rejected them as baselines, and I cancelled every job at 12:55, before any training finished and before any evaluation started. No success value of those arms exists.

The four baselines are published works that name the same problem, namely that the planner leaves the training data and the imagined moves are then unrealistic. Each one is re-implemented on the PLAIN top level of H-JEPA (training seed 42), with the hyperparameters of its paper, fixed before the runs. The full specification is in `/scratch/js16012/tmp/bl22/SPEC.md` (copied to `docs/baselines_spec_dec22.md`).

1. AWM (Agrawal et al. 2025, arXiv 2512.09929): one epoch of adversarial fine-tuning at learning rate 1e-5. Perturbation scales from the paper's task families: 0.20 (state) and 0.08 (action) in AntMaze and FourRoom, 0.05 and 0.02 in Push-T, Cube and Scene.
2. ACID (Seo et al. 2026, arXiv 2607.02403): an inverse-dynamics consistency cost in the level-2 planner with the adaptive weight, lambda = 0.07.
3. GRASP (Psenka et al. 2026, arXiv 2602.00475): its planner at level 2, with the paper's default settings.
4. Skill-JEPA (Coddou et al. 2026, arXiv 2611.26825): a conditional VAE action space at the top level, beta = 0.01, trained from scratch.

Runs: AntMaze, FourRoom, Push-T, Cube and Scene. Evaluation: the same 50 standard tasks and planner seeds 42/43/44 as the plain and residual rows.

Reference values at training seed 42 (mean over planner seeds), plain / residual: AntMaze 42.0 / 51.3, FourRoom 67.3 / 98.7, Push-T 37.3 / 45.3, Cube 44.7 / 53.3, Scene 49.3 / 42.0.

What I already know. Earlier runs with a constant-weight inverse-dynamics cost on the plain model (not ACID's adaptive weight, and an inverse model fitted on imagined transitions) gave a gain in Cube, a loss in AntMaze and no change in Push-T, mostly at one planner seed. A state-conditioned action prior used as a planner cost gave a gain in Cube and no change in AntMaze and Push-T. These inform predictions 2 and 4.

Predictions:
1. AWM: within 5 points of plain in the mean over the environments that finish. AWM trains the model to give the same next state for a perturbed state, so I expect its keep share to be at or below the keep share of plain.
2. ACID: at least 5 points above plain in Cube, and not above plain in AntMaze.
3. GRASP: not more than 5 points above plain in the mean over the environments that finish.
4. Skill-JEPA at the top level: within 5 points of plain in the mean over the environments that finish.
5. In FourRoom, residual stays at least 15 points above each of the four baselines.

Reporting rule: every environment whose evaluation finishes before the deadline is reported, whatever its value. An environment that does not finish is marked as not finished. No environment and no baseline is dropped after its result is seen.

## Addendum, 13:33 EST on 22 Dec: Reacher added as a sixth environment

I add Reacher at 13:33 EST, on the instruction to cover all six environments of the report. No result of any baseline exists at this time (0 result files of the four baselines on Torch). The Reacher models were trained on Cloud Bursting. Their files are copied to Torch, and Torch runs Reacher with the same code as the other five environments.

Settings for Reacher. The evaluation is the setting of the main table of the report, namely the standard tolerance with goals 100 steps ahead and a budget of 200 steps, on 50 tasks and planner seeds 42/43/44. AWM uses the scales 0.05 (state) and 0.02 (action), as its paper lists Reacher in that task family. ACID, GRASP and Skill-JEPA use the same settings as in the other environments.

Reference values at training seed 42 from Cloud Bursting (planner seeds 42/43/44): plain 96/100/96, residual 100/100/100.

Check before any baseline is evaluated in Reacher. I first evaluate the plain model on Torch. If its mean over the three planner seeds is below 94, I treat the Reacher evaluation on Torch as unverified, and I report Reacher as not run for the baselines.

Prediction 6. In Reacher every baseline is within 5 points of plain. Both of our rows are at the ceiling there, so Reacher can only show whether a remedy harms the model.

Predictions 1, 3 and 4 keep the five environments above as their mean. Reacher is reported next to them and does not enter that mean.

Correction at 13:36 EST on 22 Dec, before any result of any baseline exists. Table 4 of the AWM paper lists 2 epochs for Reacher (and 1 epoch for Push-T and PointMaze). AWM in Reacher is therefore fine-tuned for 2 epochs. The other five environments keep 1 epoch.

## Addendum, 13:56 EST on 22 Dec: where each environment runs, and one correction to AWM

No result of any baseline exists at this time (0 result files of the four baselines on Torch, and nothing has run on Cloud Bursting).

Where each environment runs. GPUs on Torch are scarce today, and the DL course account on Cloud Bursting has 26.4 GPU-hours left. Reacher therefore runs on Cloud Bursting, where its models and its plain and residual values were produced. The copy of the Reacher files to Torch is not needed. The AntMaze evaluations of the four baselines run on Cloud Bursting as well as on Torch. FourRoom, Push-T, Cube and Scene run on Torch only. Cloud Bursting runs the same final code as Torch, from a copy of the Torch code.

Rules, fixed now.
1. If both clusters finish an AntMaze cell, the table reports the Torch value, and the appendix lists the Bursting value.
2. On Cloud Bursting the plain model is evaluated again with the final code, in Reacher and in AntMaze. A baseline value from Cloud Bursting is compared with the plain value from Cloud Bursting, and the appendix lists both plain values.
3. The Reacher check of the first addendum stands (a plain mean below 94 means that Reacher is reported as not run for the baselines). It now applies to the plain re-evaluation on Cloud Bursting.

Correction to AWM. The official AWM code keeps the learning rate constant, and my first fine-tunes used the cosine schedule of my training script, which falls to zero. I cancelled those runs at 13:52 EST, before any of them was evaluated. Every AWM fine-tune now uses a constant learning rate of 1e-5.

## Addendum, 14:11 EST on 22 Dec: the step budget of GRASP, filed before any GRASP result was read

At this time one GRASP evaluation has finished (Scene, 3 result files). I have not opened a GRASP result.

An audit of my GRASP planner against the authors' code found one avoidable difference. My first GRASP jobs run 150 lifted steps per planning call, whereas the authors' released settings for a JEPA model run 750. Every other setting is the authors'.

Rules, fixed now.
1. I also run GRASP with 750 lifted steps per planning call in every environment, under the tag `<env>_l2_seg_k750_grasp`. In FourRoom and AntMaze each planner seed is its own job, as the estimated time is 6 to 10 GPU-hours per environment.
2. The table reports the value with 750 steps where that run finishes. It reports the value with 150 steps otherwise, with a mark on the cell.
3. The appendix lists both values wherever both exist.
4. The six predictions are judged on the values that the table reports.

The audit also confirmed that the evaluation jobs run correctly on the H200 nodes today (the plain model in Cube, with the final code, solved 42/44/46 against 40/48/46 in the reference run). Evaluation jobs therefore use every GPU partition from now on.

## Addendum, 14:12 EST on 22 Dec: decisions after the audit of AWM, ACID and Skill-JEPA

Result files at this time: AWM 0, Skill-JEPA 0, ACID 0. I have not opened a result of any baseline.

Nine independent auditors compared the four implementations with the papers and, where it exists, with the authors' code. The decisions below are fixed now.

1. AWM. The code matches Algorithm 3 of the paper. The fine-tune keeps its filed length, namely one epoch of my trainer (71,875 steps of 128 windows), now at a constant learning rate. This length equals 9.9, 99.7, 51.3, 55.2 and 94.8 passes over the distinct training windows of AntMaze, FourRoom, Push-T, Cube and Scene. An epoch of the paper is one pass over its data. The report states these counts.
2. ACID. No change. The weight 0.07 is the paper's value for LeWM (its values for PLDM and DINO-WM are 0.1 and 0.5). My inverse model is an MLP that I train for 20,000 steps at a learning rate of 1e-3 on 60,000 windows, whereas the paper trains a flow-matching transformer for 200,000 steps at 1e-4 on the whole data set. The report states this difference and the held-out error of each inverse model.
3. Skill-JEPA. No change to the training. The table reports the filed planner, which starts from the prior N(0, I) and keeps the box of H-JEPA, computed from the stored posterior means. The paper's planner has no box. As a check, I also evaluate the same models with the box of the prior itself (plus or minus 2.054 per dimension) in Cube, Scene, Push-T and FourRoom, and the appendix reports both.

## Addendum, 14:19 EST on 22 Dec: far goals in FourRoom, filed before any far-goal run of a baseline

The report has two far-goal settings. I add the baselines to the first one, FourRoom at three doors, as its evaluation runs on CPU nodes, which are free today. No far-goal run of a baseline exists at this time.

Setting. The same 50 far tasks, budget and CPU evaluation as the plain and residual rows (config `fourroom_l2_seg` with the task file `fourroom_tp35_cross3_goal115_n50_d1.pt`, goal offset 92, budget 322), planner seeds 42/43/44, training seed 42. Reference values at training seed 42: plain 1.3 (2/2/0), residual 24.0 (22/28/22).

Which baselines. AWM, ACID and Skill-JEPA run on CPU nodes like the reference rows. GRASP needs a GPU, as one GRASP call takes minutes on a CPU node. I run GRASP at far goals only if a GPU is free after the standard cells, and I report it as not run otherwise.

Prediction 7. At three doors in FourRoom, every baseline solves at most 10% of the tasks in the mean over the planner seeds, meaning that no baseline reaches the 24.0 of the residual predictor.

AntMaze at five cells needs about 3 GPU-hours per evaluation. I run it only if GPUs are free after the standard cells, and I report it as not run otherwise.

## Addendum, 14:43 EST on 22 Dec: run time of GRASP at 750 steps, and two changes of the compute plan

No GRASP evaluation in AntMaze has started at this time (result files: 750-step 0, 150-step 0), and I have read no baseline result in FourRoom, Push-T or AntMaze.

Measured run times at the authors' 750 steps (from the task files that the running jobs write, without any success value).
- Cube and Scene finished in about 15 minutes each.
- Push-T needs about 3.6 minutes per task with three planner seeds on one GPU, which is about 3 hours.
- FourRoom needs about 5.4 minutes per task, which is about 4.5 hours per planner seed. The limit of a job is 3 h 59 min, thus each FourRoom job needs one further submission, which continues from the finished tasks.
- AntMaze needs about 25 seconds per planning call (the projection of the agent that built GRASP), which is about 10 hours per planner seed. These runs cannot finish tonight.

Consequence for AntMaze, under the rule of the addendum of 14:11. The GRASP cell of AntMaze will hold the 150-step value with its mark, or "not finished". The 150-step run of AntMaze moves to Cloud Bursting as one job with three planner seeds, and the three 750-step AntMaze jobs on Torch stay in the queue without an expected result. I note that the cost of the 750-step loss inside a plan is much higher at step 150 than at step 750 (FourRoom 279 against 3.0, Push-T 251 against 44.5, read by an auditor from the planner logs), meaning that a 150-step cell is a weaker form of GRASP than the authors' setting. The report will say so next to the mark.

Compute. The administrators are draining the A100 nodes of Torch for security patching today. For this reason I moved the two AWM training jobs to my second Torch account at 14:37 (the same job file, the L40S partition). No setting changed.

## Addendum, 14:50 EST on 22 Dec: one rule for a cell that finishes on both clusters

Some AntMaze evaluations wait in the queue of Torch and will also run on Cloud Bursting, as I do not know which queue is faster tonight. No AntMaze evaluation of a remedy has saved a task at this time (task files on Torch: 0 for ACID, GRASP and the plain check, 0 for AWM and Skill-JEPA; nothing has run on Cloud Bursting).

Rule. If a cell finishes on both clusters, the table reports the value from Torch, as Torch holds the reference rows. The value from Cloud Bursting is then given in the notes of `jobs/06_results/remedies/` and is not used in any mean. If a cell finishes on Cloud Bursting only, the table reports that value with the mark for Cloud Bursting.

## Addendum, 18:57 EST on 22 Dec: the baselines on DROID, filed before any DROID run of a baseline

The author asked at about 18:52 EST for the four baselines on DROID, such that the end distance and the Fréchet fidelity can be compared. No DROID run of a baseline exists at this time, and no code path of a baseline has been run on DROID.

Setting. The offline DROID evaluation of the companion project: 16 evaluation clips, config `droid_l2`, planner seeds 1/2/3, training seed 42. Each baseline is applied to the plain DROID model `droid_l2o_fixed3_idm` (twin `_fd3`), with the settings that this file gives for the simulated environments. The perturbation scales of AWM are those of the manipulation family (0.05 for the state and 0.02 for the action). The reference rows are the existing DROID evaluations of the plain model, of the residual model (`droid_l2o_fact_fixed3_resid_idm`) and of the residual model with the length loss (`droid_l2o_fact_uni_resid_idm`).

Measures. The end distance over all seven action dimensions (lower is better), which the companion project fixed as its DROID measure, and the Fréchet fidelity of the H-JEPA paper (higher is better).

Which baselines can finish. ACID and GRASP change only the planner, so their runs need one fitted inverse model (ACID) and the evaluations. AWM and Skill-JEPA need a training run on DROID. A baseline whose runs do not finish before the report is frozen (22:30 EST) is reported as not run on DROID.

Prediction 8. On DROID, each baseline changes the mean end distance of plain by less than 0.10 in either direction. This is the threshold of the DROID predictions of the companion project (16 Dec), where no learned distance changed the end distance of plain by 0.10 or more.

Note on the far goals of AntMaze. At about 18:15 EST the author approved far-goal runs of AWM, ACID and Skill-JEPA at five cells in AntMaze (config `ant_l2_seg_d5`). I submitted them without a filed prediction. Prediction 7 covers the far goals of FourRoom only.

## Outcomes, state of 20:06 EST on 22 Dec

This section is added after the results. No line above it has been changed. Every value is the share of tasks solved (%) at training seed 42, as the mean over the planner seeds 42, 43 and 44. The values are those of `report/data/baselines_dec22.json`. The GRASP value of AntMaze is from the run with 150 steps per planning call, as the rule of the addendum of 14:11 states. All other GRASP values are from the runs with 750 steps.

The five environments of Predictions 1, 3 and 4 have finished for all four baselines. The mean of plain over these five environments is 48.1.

- Prediction 1 (AWM within 5 points of plain in the mean) holds. The mean of AWM is 49.6, which is 1.5 points above plain.
- Prediction 2 (ACID at least 5 points above plain in Cube, and not above plain in AntMaze) fails in both parts. In Cube, ACID is 4.7 points above plain (49.3 compared with 44.7). In AntMaze, ACID is 5.3 points above plain (47.3 compared with 42.0).
- Prediction 3 (GRASP not more than 5 points above plain in the mean) holds. The mean of GRASP is 30.8, which is 17.3 points below plain.
- Prediction 4 (Skill-JEPA within 5 points of plain in the mean) fails. The mean of Skill-JEPA is 58.3, which is 10.1 points above plain. Skill-JEPA is above plain in FourRoom (88.7 compared with 67.3), Push-T (54.0 compared with 37.3) and Cube (66.0 compared with 44.7), and it is below plain in AntMaze (35.3 compared with 42.0).
- Prediction 5 (in FourRoom, residual at least 15 points above each baseline) fails for one baseline. The residual predictor solves 98.7. It is 35.3 points above AWM (63.3), 32.7 points above ACID (66.0) and 71.3 points above GRASP (27.3). However, it is only 10.0 points above Skill-JEPA (88.7).
- Prediction 6 (in Reacher, every baseline within 5 points of plain) holds for ACID, which solves 98.7 compared with 97.3 for plain. The Reacher runs of AWM, GRASP and Skill-JEPA have not reached Torch, thus the prediction is not judged for them.
- Prediction 7 (at three doors in FourRoom, every baseline at most 10%) holds for the three baselines that ran. ACID solves 0.7 and Skill-JEPA solves 2.0. AWM solves 0 at two planner seeds, and its third planner seed has solved 0 of 44 tasks with 6 tasks left. The mean of AWM is thus at most 4.0, whatever the last six tasks give. GRASP was not run at far goals, as no GPU was free for it.
- Prediction 8 (DROID) is not judged yet, as the DROID runs have not all finished.

Far goals in AntMaze (five cells). I filed no prediction for this setting. AWM solves 18.7 and ACID solves 14.7 there, compared with 8.7 for plain, 5.3 for the residual predictor and 28.7 for the residual predictor with the length loss. Skill-JEPA solves 7.3. The values of plain, of the residual predictor and of the combination are from 2 and 3 December, thus I evaluate plain again with the final code at five cells as a control. This control has not finished.

Three of the eight predictions hold in full (1, 3 and 7 for the baselines that ran), three fail (2, 4 and 5), and two are open in part (6 and 8).

Correction to the outcome of Prediction 6 (20:16 EST on 22 Dec). Rule 2 of the addendum of 13:56 says that a value from Cloud Bursting is compared with the value of plain that was measured on Cloud Bursting with the final code. This value is 98.0 in Reacher, and the 97.3 that I wrote above is the value of plain from December. ACID (98.7) is thus 0.7 points above plain. The outcome does not change.

Note (20:11 EST on 22 Dec). The correction above was written at 20:11 EST, as its commit shows. The time 20:16 in its first line is my error.

## Outcomes, state of 21:02 EST on 22 Dec: Prediction 8 and the five-cell control

This section is added after the results. No line above it has been changed.

Prediction 8 (on DROID, each baseline changes the mean end distance of plain by less than 0.10 in either direction). The values are those of `report/data/droid_remedies_dec22.json`. Each value is the mean end distance over the planner seeds 1, 2 and 3 at training seed 42, on the 16 evaluation clips. Each difference is the end distance of the baseline minus the end distance of a plain row.

- AWM. The prediction holds. AWM changes the end distance by +0.034 against the stored plain row (3.039 compared with 3.005). AWM ran on an H200. Against the plain control on the same device type (H200), the change is +0.040 (3.039 compared with 2.999).
- ACID. The prediction holds. ACID changes the end distance by +0.098 against the plain control of its own A100 job (3.103 compared with 3.005). This control equals the stored plain row.
- GRASP. The prediction holds. GRASP with 750 steps per planning call changes the end distance by +0.050 against the same control (3.055 compared with 3.005).
- Skill-JEPA. The prediction does not hold. Skill-JEPA changes the end distance by -0.115 against the stored plain row (2.890 compared with 3.005).

The plan of a clip depends on the type of device. For this reason the report claims no order of the methods on DROID.

The five-cell control in AntMaze. Plain was evaluated again with the final code at five maze cells in AntMaze (tag `ant_l2_seg_d5_b22plain`). It solves 12.7% of the tasks (planner seeds 8/16/14). The run of 2 December solves 8.7% (8/10/8). These values are in `report/data/baselines_dec22.json` (keys `plainchk` and `plain`, then `far` and `ant5`). 140 of the 150 tasks have the same outcome in both runs. 2 tasks are solved only in the run of December, and 8 tasks are solved only in the control. The rows of the residual predictor and of residual + length loss at five cells were not evaluated again, as the GPU queue gave a start estimate of 29 December (sbatch --test-only at 20:33 EST).

Outcome of Prediction 6, completed (23:20 EST on 22 Dec). The Reacher runs of AWM, GRASP and Skill-JEPA have reached Torch. AWM solves 100.0, GRASP with 750 steps solves 96.7 and Skill-JEPA solves 97.3, compared with 98.0 for plain, which was measured on Cloud Bursting with the final code. ACID solves 98.7. Every baseline is within 5 points of plain, so Prediction 6 holds for all four baselines.
