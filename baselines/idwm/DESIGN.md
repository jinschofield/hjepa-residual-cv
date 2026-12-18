# ID-WM re-implementation (baseline for the H-JEPA residual project, CV course)

Paper: "Hierarchical World Models with Implicit Dynamics", arXiv 2610.42146v1 (https://arxiv.org/html/2610.42146v1). No official
code. Project page https://id-wm.github.io. Quotes below come from the HTML version, read on 2026-12-10.
Code: `/scratch/js16012/baselines/idwm` (package `idwm/`, `scripts/`, `configs/`, `tests/`, `kit/`). Status: Dec 11 fidelity pass
(items marked [Dec 11]); unit tests run in a CPU job; NOT run on GPU. Paper re-read 2026-12-11; NWM and DINO-WM code read from GitHub.

## 1. Why this replaces the Nov-19 re-implementation

The reach-project version (`h_jepa/reach/{planner,train_gen,cfm}.py`) failed an audit. Each defect and the fix:

| Defect (Nov 19) | Paper | Now |
|---|---|---|
| Random shooting over 64 generator chains | CEM over the noise sequence Z, 300 samples, 30 elites, 30 iterations (Table 10; Alg. 2) | `idwm/planner.py::plan_high`, `idwm/cem.py` |
| Subgoals 10 env steps apart (2 blocks) | Delta = 5 frameskipped steps = 25 env steps (Sec 4.4; Table 4 default) | `--delta 5`, frameskip 5 |
| Flow-matching MLP generator | DDPM with a CDiT backbone (vision); 250 training steps, 25 DDIM steps (Sec 6.7, 6.10) | `idwm/cdit.py`, `idwm/diffusion.py` |
| 1 subgoal executed per call, then replan | All H_hi = 5 subgoals executed, 5 low-level actions each, then replan (Alg. 1; Sec 3.2) | `_Base._step` state machine |
| Low level = H-JEPA level 1 + CEM in raw blocks | DINO-WM low level (Sec 4.6) | `idwm/dinowm.py` (native); H-JEPA level 1 kept only in the ablation |
| Untuned | Paper's own values (Tables 9-12); alpha = 2 from Sec 6.6; no tuning on evaluation tasks | `configs/pusht_idwm.yaml` |

## 2. Components and the text each follows

### 2.1 Representation (decision 1)
- Primary = ID-WM-native. Sec 4.6: "Observations (3x64x64 images) are encoded into 4x8x8 latents using a pretrained Stable Diffusion
  VAE". Both levels plan in this latent. The low level must reach subgoals that the high level generates, so the low level must
  predict the same SD-VAE latent. Weights: `stabilityai/sd-vae-ft-ema` (the VAE of DiT and NWM). Latent = posterior mean x 0.18215.
  Implementation: `idwm/sdvae.py`, plain torch with diffusers' module names. The Bursting environment has no diffusers, and we do not
  change that environment. The smoke job checks the loaded weights by reconstruction PSNR (pass if >= 22 dB at 64x64).
- Ablation = H-JEPA level-1 latents. The same planner and generator run on the frozen level-1 latent (192-d vector, 8 tokens of 24).
  The low level is H-JEPA's own level-1 predictor with history 1. This puts both planners on one representation.
  Implementation: `idwm/latent_solver.py`, `configs/pusht_idwm_latent.yaml`, `train_hl.py --kind vector`. The smoke job tests this
  path if its files are on Bursting. It is NOT in the GPU job (see section 6).
- Preprocessing: the dataset and the env both render 224x224. Training and evaluation both call `to64_uint8` (antialiased bilinear
  resize, rounded to uint8) and then scale to [-1, 1]. The paper does not say how it resized.

### 2.2 High-level model (Sec 3.1.1)
- "we formulate the high-level world model as a conditional diffusion probabilistic model (DDPM)". The loss is noise prediction
  (Eq. 2: "The training objective is to predict the noise eps"). The denoiser input is (x_j, j, s_t).
- Macro-action = initial noise. Quote: "z_t in R^d denote[s] the initial noise vector x_K used for sampling the next subgoal". The map is
  "deterministic" DDIM (Eq. 3, G_theta(s_t, z_t)). We use DDIM with eta = 0 from x_K := z.
- Steps. Sec 6.7: "vision-based experiments train with 250 steps and use 25 DDIM steps at inference". We read "250 steps" as diffusion
  timesteps, matching the state-based sentence "50-step noise schedule for both DDPM training and DDIM inference". DDIM timesteps
  0, 10, ..., 240 (DiT's `space_timesteps("ddim25")`).
- Schedule: not stated. We use NWM/DiT's linear schedule rescaled to K steps (NWM `create_diffusion(noise_schedule="linear")`),
  beta in [1e-4, 0.02] x 1000/K. Epsilon target, no guidance (none is mentioned).
- **[Dec 11 change] Backbone = NWM's CDiT, block for block.** Sec 6.10: "we employ a CDiT [10] backbone", [10] = NWM. Checked against
  NWM's code (github.com/facebookresearch/nwm `models.py`, read 2026-12-11): `CDiTBlock` has 11 adaLN-Zero modulation vectors;
  "x_cond_norm = modulate(self.norm_cond(x_cond), shift_ca_xcond, scale_ca_xcond)", i.e. the CONTEXT tokens are modulated by c too;
  cross-attention is `nn.MultiheadAttention(..., add_bias_kv=True, bias=True)`; self-attention is timm `Attention(qkv_bias=True)`; the MLP
  uses GELU(tanh); the positional embedding is learned, `pos_embed (context_size + 1, num_patches, hidden)`, initialised N(0, 0.02), and
  shared patch embedding for context and target; init = xavier for Linear, zero adaLN and zero final layer (`idwm/cdit.py`). Because
  the context modulation depends on c (which contains the diffusion step), context keys/values are recomputed at every DDIM step (about
  +12% planner FLOPs); only the context's patch embedding is cached per chain step. (Before Dec 11 the context was unmodulated to cache
  K/V, with a fixed sin-cos position embedding: both removed.)
- Conditioning: c = t_emb + Delta_emb, Delta embedded by a second sinusoidal `TimestepEmbedder` as NWM embeds its relative time
  (`time_embedder(rel_t)`). Sec 3.1: "c is the temporal distance Delta". NWM's action embedding has no ID-WM counterpart. We train one
  Delta = 5 (Sec 4.4 uses only Delta = 5; Figs 4 and 11 show one model at several Delta: a minor deviation with no effect at Delta = 5).
- Deviation (stated): `learn_sigma = False`. NWM learns a variance range with the hybrid loss; ID-WM Eq. 2 is the epsilon loss only, and
  deterministic DDIM never uses the variance.
- Size: CDiT-S (depth 12, width 384, 6 heads, about 33M parameters), patch 1, so 64 tokens. The paper does not give a size. NWM's
  headline model is CDiT-XL (about 22x the cost per denoising call). This is a deviation forced by the budget (section 4).
- Optimiser: Table 9 ("High-level dynamics model training", all environments): lr 1e-4, weight decay 0.1, warm-up 200. Table 9's
  architecture rows (Emb 56, Down Dims [256], Kernel 3, Groups 8) describe the state-based U-Net and do not apply to CDiT.
  **[Dec 11 change]** EMA 0.9999 and gradient clip 10 follow NWM (`train.py update_ema(decay=0.9999)`, config `grad_clip_val: 10.0`);
  the paper states neither for ID-WM.
- Data: pairs (s_t, s_{t+25}) for every t of every training episode, including the rotated copies (2.6).

### 2.3 Low-level model (Sec 3.1.2; Sec 4.6; Tables 11-12) [Dec 11 change]
- "ID-WM uses DINO-WM as its low-level world model" (Sec 4.6). "Consistent with Zhou et al. [8], we utilize an MLP action encoder"
  (Sec 3.1.2). Loss ||s_hat_{t+1} - s_{t+1}|| (Eq. 4), implemented as DINO-WM's MSE.
- Structure from DINO-WM's code (github.com/gaoyuezhou/dino_wm, `models/visual_world_model.py`, `models/vit.py`): every patch token
  = [visual feature, proprio embedding, action embedding] (`concat_dim=1`, repeats 1); action encoder Conv1d(10 -> 10)
  (`action_emb_dim: 10`), **proprio encoder Conv1d(4 -> 10) (`proprio_emb_dim: 10`) on Push-T's proprio (agent xy + velocity,
  `with_velocity: true`)**, both normalised by training statistics; vit-pytorch attention (pre-norm, dim_head 64, no qkv bias,
  attention dropout), learned (frame, patch) position embedding, frame-causal mask; teacher-forced next-frame loss on the non-action
  dims ("z_loss = self.emb_criterion(z_pred[..., :-self.action_dim], z_tgt[..., :-self.action_dim].detach())"): visual MSE + proprio MSE
  (target = detached embedding of the next proprio), weighted per element as DINO-WM's (384 visual : 10 proprio per patch); rollout keeps
  the predicted frame including its predicted proprio and replaces only the action part ("replace_actions_from_z"), window <= 3 frames.
- Two trained low levels; the job uses the one with the lower validation open-loop error (mean of the 5-step rollout latent MSE from 1
  and from 3 history frames, `check.json: select_mse`), never an evaluation score. Both curves and checks are kept
  (`ll_wide/`, `ll_narrow/`, `ll_select.json`).
  - **wide = DINO-WM's vision predictor config** (`conf/predictor/vit.yaml`: "depth: 6, heads: 16, mlp_dim: 2048, dropout: 0.1,
    emb_dropout: 0"). DINO-WM's width is the frozen encoder's feature width plus 10 + 10; with DINOv2 ViT-S that is 384 + 10 + 10 = 404.
    The SD-VAE patch has 4 channels, so a linear layer embeds it to 384 and a linear head reads the prediction back to the 4-channel
    latent. Loss, planning cost and subgoals stay in the SD-VAE latent, the frozen-encoder space (DINO-WM's targets are frozen features).
  - **narrow = ID-WM Table 12 literally** (depth 6, heads 8, MLP 64, dropout 0, emb dropout 0) on the raw patch: 4 + 10 + 10 = 24.
    Table 12 ("Shared hyperparameters for WM training", with "Pool: Mean" copied from DINO-WM's vit.yaml) most likely describes the
    state-based adaptation; we train it because it is the paper's own table.
- Optimiser: AdamW lr 5e-4 for predictor and encoders (Table 12; DINO-WM `predictor_lr = action_encoder_lr = 5e-4`), torch-default
  weight decay (DINO-WM's `torch.optim.AdamW`), batch 32 (DINO-WM). Table 11 (PushT): history 3, frameskip 5. bf16 autocast on GPU.
- Training length: DINO-WM's config is 100 epochs (about 7M steps at batch 32). We train 200k steps (about 2.7 passes over the
  unrotated windows, 0.7 over the rotated set) and log the validation curve. Deviation, budget.
- History at planning: the World stacks 3 frames (pixels and proprio) 5 env steps apart. The actions between those frames are the last
  two blocks the harness actually executed. Padding frames from before step 0 are dropped, so planning at step 0 starts from the
  current frame only (DINO-WM always plans from the current frame; we use the history the model was trained with).

### 2.4 Planner (Sec 3.2; Alg. 1-2; Eqs. 5-6; Tables 7, 10)
- High level. CEM over Z = (z_1..z_5) with 300 samples, top-30, 30 iterations, var scale 1. The first sample of each iteration is the
  current mean, and the final mean is returned (DINO-WM's CEM). Cost (Eq. 5): ||s_hat_{H_hi} - s_g||_2 + alpha * L_reg(Z), with
  L_reg = E_i[max(0, |z_i| - tau)^p] (Eq. 6) and tau = 2, p = 1, |z_i| read element-wise (a vector norm in 256 dims would always exceed
  tau = 2). alpha in {0, 2} (Table 10); Sec 6.6 says "planning with non-zero noise regularization (alpha>0) consistently yields higher
  success rates", so alpha = 2. The cost is on the last subgoal only (Eq. 5; Sec 6.8).
- Low level. For each subgoal: CEM over 5 frameskipped actions (10-d each, normalised) with the same CEM settings (Sec 6.11.1: the
  levels "share the same CEM planner configurations, except that action regularization is applied only in high-level planning"). Cost
  ||s_hat_{H_lo} - s_i||_2 on the latent: a generated subgoal is an SD-VAE latent and has no proprio, so DINO-WM's proprio term cannot
  apply here. No clipping (DINO-WM's CEM does not clip).
- Execution (Alg. 1). Execute all 5 actions (25 env steps), observe, plan the next subgoal from the observed state. After 5 subgoals
  (125 env steps), make a new high-level plan.
- Stopping. Sec 6.11.1: "Success is evaluated, and the planner may stop, after each plan is fully executed"; Sec 4.4: "up to 15 replans".
  An env that is successful at a plan boundary stops planning (saves compute, does not change any score).
- **[Dec 11 change] Flat baselines (`mode=flat`)**, Table 3's DINO-WM row ("a flat single-level world model planner"), cost = DINO-WM's
  planning objective (`planning/objectives.py objective_fn_last`, `plan_pusht.yaml` "alpha: 1"): MSE(last predicted visual, goal
  visual) + 1 x MSE(predicted proprio embedding of patch 0, encoded goal proprio).
  - Paper-comparable row `flat7`: Table 7, "CEM planner configuration shared by ID-WM and SL-WM in all reported results": SL-WM
    "300 | 30 | 15 | 25" (samples, elites, replans, horizon): horizon 25 frameskipped actions, all executed (125 env steps), 15 replans
    = 1875 env steps, the same budget as ID-WM.
  - Secondary row `flat5`: horizon 5, execute 5, replan (75 plans in 1875 steps); run at budget 1875 only with `IDWM_FLAT5_1875=1`.
- **[Dec 11 fix]** The low level's action history is now the last two EXECUTED blocks (min(receding_horizon, horizon) blocks per call);
  before, it was the last two PLANNED blocks, which was wrong whenever the harness executed fewer blocks than were planned.
- The harness runs evaluations under `sdpa_kernel(MATH)`; the solver re-enables the fused attention kernels for its own forward passes.

### 2.5 Evaluation (decision 2)
- Harness: `h_jepa/planning_eval.py` without changes. `scripts/eval_idwm.py` replaces only the policy builder (and, for the native path,
  the pixel transform and the action scaler; proprio is normalised inside the solver with the low level's training statistics).
- **Headline (paper protocol): plan-boundary success at budget 1875 (15 plans x 125 env steps; Sec 4.4 "maximum horizon of 2000
  environment steps", "up to 15 replans") at d = 25, 50, 75**, against Table 3: ID-WM 0.90 / 0.60 / 0.50, DINO-WM 0.84 / 0.16 / 0.00.
  Secondary: per-step success (the H-JEPA rule, any step), and the H-JEPA-protocol rows at budget 90 (`idwm_d75_b90`, `flat5_d75_b90`).
- Success rule: the env's `eval_state` (position error < 20 over agent and block, angle error < pi/9), identical to DINO-WM's.
- **[Dec 11 fix] Task files d = 25 and 50.** The smoke job reported "reproduction at d=25/50 blocked" because the H-JEPA d=75 file
  (Oct 19) predates the harness's `task_info` field, and `make_tasks.py` stopped. It now rebuilds the eval config from the recipe that
  made the d=75 file (H-JEPA README 4.2: `--config-name pusht_flat ... eval.dataset_name=pusht_expert_val seed=42`), regenerates d=75 and
  asserts identical episodes and start steps before writing d=25 and d=50. If that assertion fails the smoke job still says WARN, and
  only d=75 runs.
- Goals: "the goal is sampled from a held-out validation set and is known to be d steps away" (Sec 4.6); d counts env steps (Sec 4.5:
  DINO-WM's benchmark "evaluates goals 25 steps away" = goal_H 5 x frameskip 5). Our validation split has 21 episodes, 50 tasks each d.
- Planner seed = training seed = 42. Each chunk reseeds the planner (harness behaviour).

### 2.6 Training data (decision 3)
- Training: `$H/pusht_expert_train.h5` only: 18,685 episodes, 2,336,736 frames. This is DINO-WM's Push-T set; Table 11 gives 18,500.
- **[Dec 11 change] Rotation augmentation.** Sec 4.6: "We use the state-based PushT dataset augmented with four 90 deg rotations for
  spatial robustness." `encode_pusht.py --rotations 4` encodes each 64x64 frame at 0, 90, 180, 270 degrees (exact `torch.rot90` of the
  uint8 image) and stores each rotation as whole episodes; actions (relative agent-target offsets) and proprio velocities rotate as
  vectors ((dx, dy) -> (dy, -dx) per quarter turn), agent positions as points ((x, y) -> (y, 512 - x)); the mapping follows the env's
  renderer (world x = image column, world y = image row) and is unit-tested. Action and proprio statistics are taken over all
  rotations. 9.35M training frames.
  Caveat (env distribution): rotated frames are partly off the evaluation distribution. The env draws the fixed green goal T
  (`render_goal = 1`) and the evaluation tasks are unrotated, so in 3 of 4 training copies the green T sits where the env never draws
  it. The paper trained this way, so we do too. With 100k high-level steps the unrotated data is seen 1/4 as often as before.
- Validation: `$H/pusht_expert_val.h5` (21 episodes, unrotated). It is used for validation losses, low-level selection and as the
  source of task files. It is never used for training (except the smoke job's throwaway tiny models).
- Not done: the state-based augmentations of Sec 6.3 (they belong to the state-based PushT-Aug setting, not the vision setting).

### 2.7 Training length (decision 4)
- Sec 6.12 shows the reachable set at 20 ... 20,000 training steps: "By approximately 200 to 600 training steps" the coarse reachable
  region appears. No batch size is given. We train 100k steps at batch 256. EMA snapshots at 20k, 50k and 100k. The planner uses the
  final EMA. No checkpoint is chosen on evaluation tasks.

## 3. Sanity reproduction (before any comparison)

Target, Table 3 (vision Push-T, success): ID-WM d=25 0.90, d=50 0.60, d=75 0.50; DINO-WM 0.84 / 0.16 / 0.00.
Our protocol: task files at d = 25, 50, 75 from the validation split, budget 1875, plan-boundary success; ID-WM and the Table-7 flat
baseline (`flat7`) both run.

Pass criteria (set before any result):
1. ID-WM plan-boundary success is within +/-0.15 of 0.90 / 0.60 / 0.50 (50 tasks, one seed: SE about 0.07 at 0.5).
2. ID-WM minus flat7 is >= 0.2 at d=50 and at d=75.

If either fails, we diagnose before using ID-WM in any comparison: `ll_select.json` (both low levels' open-loop errors), subgoal reach
error and high-level cost curves in `solver_diag.jsonl`, and whether flat7 is near the paper's DINO-WM row. Exact agreement is not
expected: the paper's validation set, model size and training length are unstated, and one seed is run.

## 4. Compute estimate (A100 40 GB; the CV account allows only `c12m85-a100-1`) [recomputed Dec 11]

FLOPs per call (forward, bf16): CDiT-S with the modulated context about 3.8 GFLOP (64 target + 64 context tokens); DINO-WM wide predictor
about 8.5 GFLOP at a full 3-frame window (192 tokens x 404 wide); narrow predictor about 0.6 GFLOP. Per env and plan: high level
30 x 300 x 5 x 25 = 1.125M CDiT calls = 4.3 PFLOP; low level 5 subgoals x 30 x 300 x 5 calls = 1.9 PFLOP (wide) or 0.13 (narrow).
Table-7 flat plan (horizon 25, 125 env steps): 1.9 PFLOP (wide) or 0.13 (narrow). Throughput assumed 100 TFLOP/s effective (central)
or 50 (pessimistic). Plans per env: a success after k plans costs k, a failure 15.

| Stage (Push-T, seed 42) | wide LL selected | narrow LL selected |
|---|---|---|
| S1 encode training split x 4 rotations + validation | 0.7 | 0.7 |
| S2 train HL (100k x 256) + both LL (200k x 32) side by side | 2.5 | 2.5 |
| ID-WM d25/d50/d75 at 1875, paper-like success (0.9/0.6/0.5) = about 1,000 env-plans | 17.4 | 12.3 |
| flat7 d25/d50/d75 at 1875 (0.84/0.16/0.0) = about 1,600 plans | 8.4 | 0.6 |
| budget-90 rows (idwm_d75_b90, flat5_d75_b90) | 1.0 | 0.8 |
| **Total, central** | **about 30** | **about 17** |
| Total if success is lower (0.6/0.3/0.2: about 1,550 ID-WM env-plans) | about 39 | about 24 |
| Total at 50 TFLOP/s with the lower success | about 75 | about 45 |

- The job runs the headline rows first (S3 order: ID-WM d75; ID-WM d50 then d25; flat7 d25/50/75; budget-90 rows; flat5 at 1875 only
  with `IDWM_FLAT5_1875=1`, about +7 h wide). Each submission is 12 h and resumes; central needs 2-3 submissions.
- `idwm_status.sh` prints the measured seconds per solver call per row after the first chunks; use them to decide whether to resubmit.
  Budget rule (coordinator): ID-WM <= about 30 A100-h. If the first submission's measured rate projects past that, stop after the ID-WM
  headline rows and drop flat7 at d=25 first.
- L4 is about 2.5x slower; the CV account cannot submit to L4 anyway.

## 5. Fidelity check list

- [x] CEM over noise, 300 / 30 / 30, var 1, final mean (Table 10, Alg. 2)
- [x] H_hi = 5, H_lo = 5, Delta = 5 x frameskip 5 = 25 env steps (Sec 4.4, Tables 4, 10, 11)
- [x] All 5 subgoals executed per plan; new plan after them; success checked at plan boundaries; at most 15 plans (Alg. 1; Sec 3.2, 4.4)
- [x] Cost = last-subgoal L2 + alpha * hinge noise regulariser, alpha 2, tau 2, p 1 (Eqs. 5-6; Sec 6.6)
- [x] DDPM, epsilon loss, deterministic DDIM from x_K = z, 250 / 25 steps (Sec 3.1.1, 6.7)
- [x] CDiT backbone = NWM's block incl. context modulation, add_bias_kv cross-attention, learned pos_embed, NWM init, EMA 0.9999,
      clip 10 (Sec 6.10; NWM code) [Dec 11]; size CDiT-S (paper silent; deviation); learn_sigma off (Eq. 2)
- [x] SD-VAE 64x64 -> 4x8x8 (Sec 4.6)
- [x] DINO-WM low level with proprio (Conv1d 4 -> 10) and action (Conv1d 10 -> 10) streams, DINO-WM z_loss and rollout (Sec 4.6;
      DINO-WM code) [Dec 11]
- [x] Two low levels: DINO-WM vision config (heads 16, MLP 2048, dropout 0.1, width 404) and Table 12 literal (width 24); chosen by
      validation open-loop error [Dec 11]
- [x] Low-level CEM shares the high-level settings; no action regulariser at the low level (Sec 6.11.1)
- [x] Flat DINO-WM baseline at Table 7's SL-WM setting (horizon 25, 15 replans) with DINO-WM's objective incl. proprio alpha 1 [Dec 11]
- [x] Low-level action history = executed blocks [Dec 11 fix]
- [x] Optimiser lr 1e-4, wd 0.1, warm-up 200 (Table 9); LL lr 5e-4 (Table 12)
- [x] Four 90-degree rotations of the training split (Sec 4.6) [Dec 11]; env-distribution caveat in 2.6
- [x] Headline = plan-boundary success at budget 1875 at d = 25 / 50 / 75 (Table 3 protocol); per-step secondary [Dec 11]
- [x] Task files d = 25 / 50 from the d = 75 file's sampler, proven by regeneration [Dec 11 fix]
- [x] Training split only; validation only for losses, low-level selection and task files
- [ ] Batch size, training steps, schedule type, CDiT size: not in the paper; chosen as above
- [ ] Seeds: 1 (paper: 3)
- [ ] Reproduction criteria in section 3 met (pending runs)

## 6. Not in the first job (ask before running)
- The H-JEPA-latent ablation: train `train_hl.py --kind vector --data $H/l3cache/pusht_l1_train.pt` (CDiT-S, about 1 A100-h) and
  evaluate with `configs/pusht_idwm_latent.yaml` (`policy=` the Push-T H-JEPA checkpoint whose level 1 made the cache) at budget 90 (about
  0.6 A100-h). The cache must be on Bursting; the smoke job reports whether it is.
- More seeds (43, 44) and the other environments (AntMaze, Cube, FourRoom, Scene, Reacher). Each needs a task-file success rule, an
  encode of its training split and about 3 A100-h per seed.

