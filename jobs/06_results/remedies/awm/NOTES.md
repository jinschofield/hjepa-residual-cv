# AWM baseline (Agrawal et al. 2025, arXiv 2512.09929, Eq. 6 and Algorithm 3): notes of the worker, 22 Dec 2026

## What the code does
Files: `/scratch/js16012/H-JEPA_official/h_jepa/awm.py` (new) and three opt-in lines in `train_l3.py` (flags `--awm_z`, `--awm_a`; the hook after the prediction loss; the log values). Backup of the shared file before my edit: `train_l3.py.bak_dec22_awm`. With both flags at 0 (the default) train_l3 runs as before.

Notation: z_t = top-level state (output of the level-2 encoder at a segment boundary, the predictor's state input), a_t = latent macro-action (output of the action encoder, 4 numbers, the variable that the level-2 planner searches), c(a) = action_embed(a) + dur_embed(length / d_max) = the conditioning that the predictor consumes, f = the plain top-level predictor with a history of 3 states.

Per minibatch (128 windows of 4 states and 3 macro-actions):
1. Radii, once, from the first minibatch: eps_z = lambda_z * mean_j std(entries of the state window j), eps_a = lambda_a * mean_j std(entries of the action window j). They are written to `eps_<name>.json` in this folder and read back after a requeue.
2. Inner step with the inputs held constant: dz ~ U(-eps_z, eps_z), da ~ U(-eps_a, eps_a); g = gradient of sum_dims || f(z_{1:3} + dz, c(a_{1:3} + da)) - z_{2:4} ||^2 (mean over windows and steps) with respect to (dz, da); dz <- clip(dz + 1.25 eps_z sign(g_z), -eps_z, eps_z), and the same for da.
3. Outer step: L_pred = MSE( f(z_{1:3} + dz, c(a_{1:3} + da)), z_{2:4} ) with the unperturbed target. Total loss = L_pred + SIGReg + duration term, as in the plain arm (SIGReg and the duration head read the unperturbed states and actions). The gradient reaches the predictor, the action encoder, action_embed and the level-2 encoder, as in the base run.
Fine-tune: `--init_from <plain>_object.ckpt --epochs 1 --lr 1e-5`, i.e. one epoch of the train_l3 schedule (71,875 steps, batch 128), AdamW with the base weight decay, same trainable parts as the plain arm, training seed 42.
Scales (the paper's Table 4, by task family, fixed in SPEC.md): AntMaze and FourRoom lambda_z 0.20, lambda_a 0.08; Push-T, Cube and Scene lambda_z 0.05, lambda_a 0.02.

## Differences from the paper
1. Base model. The paper fine-tunes a flat DINO-WM (frozen DINOv2 encoder, ViT predictor, raw actions through an action encoder). Here the model is the plain top level of H-JEPA on the frozen level 1. The level-2 encoder is trainable (as in the plain arm), whereas the paper's encoder is frozen.
2. What "action" is. The paper perturbs the action embedding. Here the perturbation is on the 4-number latent macro-action (the action encoder's output, which the planner searches), and the perturbed latent passes through the unchanged conditioning map. The duration embedding is not perturbed.
3. No proprioceptive input exists at the top level, so there is no third radius.
4. Time steps. Algorithm 3 loops over the steps of a trajectory. Here the three steps of a window are perturbed in one vectorized signed-gradient step (the paper's text calls the procedure a single step of a PGD-style attack).
5. Learning-rate schedule. The paper states a rate of 1e-5. Here the rate starts at 1e-5 and follows the cosine schedule of train_l3 to 0 over the one epoch (the same as earlier fine-tune controls).
6. Epochs. The paper uses 1 epoch (PushT, PointMaze, Rope, Granular) or 2 (Wall, Reacher). Here 1 epoch everywhere (fixed in SPEC.md).
7. Reading of Table 4. I read its eps columns as the scaling factors lambda (the radius is lambda times the std of the first minibatch, as in Algorithm 3 and Section E.2).
8. Std of Algorithm 3. I read std({x^j_1..x^j_T}) as the standard deviation over all entries (steps and dimensions) of window j, then the mean over windows.
9. Planner. The paper evaluates Adam gradient planning with a weighted goal loss on the fine-tuned model. Here the H-JEPA planner is unchanged, so only the world model differs from the plain row.
10. No "fine-tune without perturbation" control was run today (controls `ft_ctl` exist for Push-T and Cube only, from Nov 29).

## Smoke test (CPU, job 27633624, 30 steps each, all rc=0; log `logs/b22_awm_smoke_27633624.out`)
- default path (no flag) from the plain AntMaze weights: pred 0.052, no AWM line.
- AntMaze, 0.20 / 0.08: std state 0.933, action 1.061 -> eps_z 0.1865, eps_a 0.0849 (validation cache; the real run measures its own on the training cache). pred (adversarial) 0.89 -> 0.78 against pred_clean 0.055 -> 0.066; mean |dz| 0.161 = 0.86 eps_z, which is the expected value for a uniform start and a 1.25 eps step.
- Push-T, 0.05 / 0.02: eps_z 0.0480, eps_a 0.0223. pred (adversarial) 0.129 -> 0.089 against pred_clean 0.082 -> 0.057.
- Radii file read back in a second run: identical log lines.
- Cost: about 1.5 times the base step on CPU (300 against 190 ms).
Observation before any success value: with the navigation scales the adversarial loss is 12 to 16 times the clean loss, so this setting asks for a large change of the model.

## A trap that the job file avoids
train_l3 loads `--init_from` AFTER `resume.pt`. After a requeue this would put the plain weights back over a partly fine-tuned model. `pack_train_awm.sbatch` leaves `--init_from` out when `resume.pt` exists.

## Timing note for the main session
One epoch of train_l3 is 71,875 steps (the default `--steps_per_epoch`), so the plain arm's 5 epochs are about 1.6 to 2.3 hours on a GPU, and not 20 to 30 minutes.

## Launched (13:13 EST), all on Torch, account torch_pr_236_cds, time limit 3:59, --requeue
- 27634086 `b22_awm_train_a`: AntMaze, FourRoom, Push-T as three processes on one GPU. Started 13:15 on ga034.
- 27634087 `b22_awm_train_b`: Cube, Scene as two processes on one GPU. Started 13:18 on gh119.
- Evaluations (packed, planner seeds 42/43/44, `pack_eval.sbatch`, afterok): 27634095 ant, 27634097 fourroom, 27634101 pusht (after 27634086); 27634102 cube, 27634160 scene (after 27634087).
- Job files: `pack_train_awm.sbatch`, `launch_awm.sh`, `smoke.sbatch` in this folder; ids in `jobs.txt`.

Measured radii on the training cache (first minibatch, fixed; files `eps_<name>.json`):
| env | std state | std action | eps_z | eps_a |
|---|---|---|---|---|
| AntMaze (0.20 / 0.08) | 1.0122 | 1.0610 | 0.2024 | 0.0849 |
| FourRoom (0.20 / 0.08) | 0.9945 | 1.0910 | 0.1989 | 0.0873 |
| Push-T (0.05 / 0.02) | 0.9805 | 1.1163 | 0.0490 | 0.0223 |
| Cube (0.05 / 0.02) | 0.9924 | 1.1111 | 0.0496 | 0.0222 |
| Scene (0.05 / 0.02) | 0.9845 | 1.1097 | 0.0492 | 0.0222 |

First 2,000 steps on the GPU (adversarial prediction loss against the unperturbed one): AntMaze 0.255 against 0.116, FourRoom 0.088 against 0.018, Push-T 0.038 against 0.022. Step time 35 to 49 ms with three processes on one GPU, so one epoch takes about 45 to 60 minutes. The trainings should end at about 14:15, and the evaluations start after them.

Results will be at `/scratch/js16012/hjepa_home/results/<plain>_awm_fd2/<env>_l2_seg/p4{2,3,4}/metrics.yaml`, with <plain> = l2o_fixed2 (ant), fourroom_l2o_fixed2, pusht_l2o_fixed2, cube_l2o_fixed2, scene_l2o_fixed2.
Not done: the evaluations (queued), a kept share measurement of the fine-tuned models (prediction 1 of the filed predictions mentions it), and a fine-tune control without the perturbation.
