# Learned-distance baselines for the length loss: design (Dec 11 2026)

Status: code written and checked statically. Nothing has run. No job has been submitted. `H-JEPA_official` is unchanged (Torch
`hierarchical_solver.py` md5 6dcff241 before and after).

Label every result **"adapted to H-JEPA latents"**. These are not reproductions of the papers' agents.

## 1. What is compared

- **Base model.** The frozen PLAIN H-JEPA (`l2o_fixed2` for AntMaze, `fourroom_l2o_fixed2` for FourRoom).
  - AntMaze runs at training seeds 42, 43 and 44 (`l2o_fixed2`, `l2o_fixed2_ts43`, `l2o_fixed2_ts44`; the user, Dec 11). Each training
    seed gets its own heads, trained on that model's latents.
  - FourRoom runs at training seed 42 only. The
  planner uses its held-length-2 twin `<model>_fd2`, as for every l2o result.
- **What changes.** Only the planner's goal score at level 2. The head adds a term at the same place as POSCOST
  (`hierarchical_solver.py`, `get_cost`, directly after the POSCOST block).
- **Score.** The new term is
  `cost += W * (latent_cost(start, goal) / D(start, goal)^p) * D(plan_end, goal)^p`.
  - The ratio is computed without gradient, as POSCOST does, so at the search start the head term equals the planner's own latent term.
  - W = 1 and p = 2. POSCOST also adds a squared distance (the squared position read-out).
  - `DISTCOST_ONLY=1` replaces the score instead of adding to it. This is optional and is not in any planned job.
- **Training data.** Every head trains on level-2 latents of the TRAINING split only (`l1_train.pt`, `fourroom_l1_train.pt`, the caches the
  l2o models were trained on). The validation split (`*_l1_val.pt`) is used only for scoring. Evaluation trajectories are never used.
- **Caveat to state with every number.**
  - The heads train on hindsight goals from offline data. They are goal-conditioned at training time, and they use no rewards and no new data.
  - They change only the planner's score, not a policy.
  - The plan end is an IMAGINED level-2 state, but the head was fitted on encoded real states. POSCOST had the same caveat.
- **Reference rows.**
  - Plain.
  - Length loss (`l2o_rand_uni`).
  - Residual (`l2o_fact_fixed2_resid`).
  - Both (`l2o_fact_uni_resid`).
  - POSCOST, the privileged upper bound: `ant_l2_seg_pc1`, and FourRoom `pc1` (CPU, one planner seed).

Seed-42 numbers already on Torch (planner seeds 42 / 43 / 44, mean):

| task set | plain | length loss | residual | both | POSCOST |
|---|---|---|---|---|---|
| AntMaze `ant_l2_seg` | 50/38/38 = 42.0 | 48/52/54 = 51.3 | 46/52/56 = 51.3 | 80/66/72 = 72.7 | 88/92/82 = 87.3 |
| FourRoom `fourroom_l2_seg` | 64/68/70 = 67.3 | 98/98/98 = 98.0 | 100 (p42 only) | 100/100/100 | 100 (p42, CPU) |
| AntMaze far `ant_l2_seg_d5` | 8/10/8 = 8.7 | 8/2/4 = 4.7 | 6/4/6 = 5.3 | 32/30/24 = 28.7 | – |
| FourRoom far (`cpu_c3` on Torch, `far_c3` on Bursting) | 2/2/0 = 1.3 | 0/2/0 = 0.7 | 22/28/22 = 24.0 | 74/60/70 = 68.0 | – |

These seed-42 gains are smaller than the 3 x 3 means in AntMaze. Over 3 x 3 the length loss gives AntMaze 35.1 -> 64.2 and
FourRoom 70.0 -> 88.7. At seed 42 alone it gives AntMaze +9.3 and FourRoom +30.7. The pre-registration (section 6) states its thresholds
against the seed-42 numbers, because this kit trains heads at seed 42 only.

## 2. Paper verification

Sources were read on Dec 11: the arXiv LaTeX source of each paper and a shallow clone of each official repository. Copies are in the
session scratchpad (`.../scratchpad/{crl,qrl,hilp}`), which is NOT durable; the quotes below are the record.

### 2.1 CRL: Eysenbach, Zhang, Salakhutdinov, Levine, "Contrastive Learning as Goal-Conditioned RL", NeurIPS 2022, arXiv 2206.07568

**Objective.**
- The default is binary NCE, not InfoNCE. Sec 3: "We will use NCE-binary [...] objective (also known as InfoMAX)".
- Sec 4.2, Eq. 5: "L(s,a,s_f^+,s_f^-) ≜ log σ(φ(s,a)^Tψ(s_f^+)) + log(1 − σ(φ(s,a)^Tψ(s_f^-)))".
- Positives: "the future state is sampled from the discounted state occupancy measure", with "t ∼ Geom(1 − γ)".
- Negatives are the other goals in the batch. Alg. 1 computes `logits = einsum('ik,jk->ij', sa_repr, g_repr)` and
  `sigmoid_binary_cross_entropy(logits=logits, labels=eye(batch_size))`. The code (`contrastive_learning.py`) takes `jnp.mean` over all
  B x B entries.
- Sec 4.4: "f(s,a,s_g) = φ(s,a)^Tψ(s_g) … We refer to this method as contrastive RL (NCE)".
- The code default is `alg = 'contrastive_nce'`. The InfoNCE variant is "contrastive RL (CPC)" (App. C), with a LogSumExp² regulariser at
  1e-2.

**Architecture and hyperparameters** (App. E, Table 2, `lp_contrastive.py`).
- Online:
  - "2 layers of size 256 with ReLU activations".
  - Representation 64, with no final activation and no normalisation. The paper reports that "normalizing the final representation …
    hurt performance".
  - Batch 256, learning rate 3e-4, discount 0.99.
- Offline:
  - Batch 1024, hidden (1024, 1024), representation 16.
  - The offline code also sets `twin_q` (two critics, logits averaged) and a behaviour-cloning coefficient of 0.05 for the actor.

**Distance read-out.**
- The paper never uses the critic as a distance.
- The optimum is Sec 4.2: "f*(s,a,s_g) = log( p^π(s_{t+}=s_g | s,a) / p(s_g) )", which is the log discounted-occupancy ratio.
- L2 and "norm" energies come from later work (JaxGCRL, arXiv 2408.11052). They are not this paper's settings.

**Actions.** The critic needs actions. Sec 4.2: "Including the actions in the input is important because it will allow us to determine
which actions to take". The paper gives no state-only variant.

**Code and licence.** github.com/google-research/google-research/tree/master/contrastive_rl, Apache 2.0.

### 2.2 QRL: Wang, Torralba, Isola, Zhang, "Optimal Goal-Reaching RL via Quasimetric Learning", ICML 2023, arXiv 2304.01203

**Objective.**
- Sec 3, eq:qrl: "max_θ E_{s∼p_state, g∼p_goal}[ d_θ(s, g) ] subject to E_{(s,a,s',r)∼p_transition}[ relu(d_θ(s, s') + r)^2 ] ≤ ε^2".
- Sec 3.2: "min_θ max_{λ≥0} −E[ φ(d^IQE_θ(s, g)) ] + λ( E[ relu(d^IQE_θ(s, s') + r)^2 ] − ε^2 )".
- "After optimization, we take −d_θ as our estimate of V*". The units are steps (cost 1 per step).
- App. C: "we use ε = 0.25, initialize Lagrange multiplier λ = 0.01 … λ is optimized via a softplus transform".
- Code (`local_constraint.py`):
  - The squared deviation is `(dist - step_cost).relu().square().mean()`.
  - λ enters as `(sq_dev - eps**2) * softplus(raw_λ)`, with `grad_mul(-1)` on λ.
- The φ transform:
  - Online: "φ(x) ≜ −softplus(15 − x, β=0.1)". The code comment says the offset "should be greater than most GT distances between
    sampled pairs".
  - Offline maze2d: offset 500, β = 0.01.
- Sampling: p_state is "the beginning state of a random transition" and p_goal is "the resulting state of a random transition". The code
  rolls the batch.

**Architecture.**
- The head is IQE, the only head QRL supports. The code says: "Only two are supported: iqe, l2", and l2 is a debugging metric.
- MRN appears only in a baseline. Its default (p = 2) is not a quasimetric; IQE paper App. C.2: "the symmetrical component ‖φ(u) − φ(v)‖²
  is not a metric".
- IQE (arXiv 2211.15120, Sec 4) has components "d_i(u, v) ≜ | ⋃_j [u_ij, max(u_ij, v_ij)] |" and the reduction
  "α · max(d_1…d_k) + (1−α) · mean(d_1…d_k)", with α = sigmoid(raw) and raw initialised to −1.
- Code defaults (online setting):
  - Encoder (512, 512) -> 128.
  - Projector (512,) -> 2048.
  - `iqe(dim=2048, components=64)`, which is 64 components x 32.
  - Critic learning rate 1e-4, λ learning rate 1e-2.
  - `num_critics=2`.
- A latent transition model T(z, a) = z + g(z, a) is trained with
  "L_transition ≜ ½( d^z(ẑ', z')^2 + d^z(z', ẑ')^2 )". It "is used to optimize both d_θ and T". It is needed only for Q and the policy,
  not for V.

**Code and licences.** github.com/quasimetric-learning/quasimetric-rl is MIT. github.com/quasimetric-learning/torch-quasimetric is
BSD-3-Clause.

### 2.3 HILP: Park, Kreiman, Levine, "Foundation Policies with Hilbert Representations", ICML 2024, arXiv 2402.15567

**Objective.**
- Eq. 3: "d*(s,g)=‖φ(s)−φ(g)‖ … the minimum number of time steps to reach g from s".
- Eq. 4: "V(s,g)=−‖φ(s)−φ(g)‖".
- Eq. 6: "E[ℓ²_τ(−𝟙(s≠g)−γ‖φ̄(s′)−φ̄(g)‖+‖φ(s)−φ(g)‖)]", where "φ̄ denotes the target representation network".
- Remark (Sec 4.1): "we use a discount factor γ … but temporal distances are undiscounted … our objective might better be viewed as finding
  the best discounted Hilbert approximation".
- Goals (App. D.2): "a geometric distribution over the future states within the same trajectory (with probability 0.625), or uniformly
  from the dataset (with probability 0.375)".
- Code only, not in the paper:
  - Two separate φ networks.
  - The target is r + γ·min(target V1, V2).
  - The advantage is computed against the mean of the two target values.
  - Each Vi regresses to its own target.
  - The distance is `sqrt(max(sq_dist, 1e-6))`.
  - Downstream code uses only the first φ.

**Architecture and hyperparameters** (Table 6, GCRL).
- φ = MLP (512, 512, 512) with GELU and LayerNorm -> 32.
- Batch 1024, learning rate 3e-4, γ 0.99, expectile 0.95, EMA 0.005, 1M steps (AntMaze).

**Read-out.** ‖φ(s) − φ(g)‖. Test-time "midpoint planning" (Sec 5.3) searches 50,000 dataset states for
argmin_w max(d(s,w), d(w,g)). It is not used here: our planner does the search.

**Code and licence.** github.com/seohongpark/HILP. Each subfolder carries MIT ("Copyright (c) 2024 HILP Authors"). There is no root
LICENSE file.

### 2.4 Paper facts that changed the plan

1. **CRL is action-conditioned and is not a distance.** The planner scores a plan END STATE and has no action there. We therefore use the
   state-only critic f(s, g) = φ(s)ᵀψ(g). The read-out is D = softplus(−f) = −log σ(f), the critic's "−log probability that g is a future
   of s". At the optimum −f ≈ −log occupancy ratio, which grows about linearly with distance under geometric discounting. This read-out is
   ours, not the paper's.
2. **QRL means IQE, not MRN.** MRN is a baseline inside QRL, and MRN's default is not a quasimetric. We implement IQE-maxmean (our own
   PyTorch code, checked against a brute-force union-length test in `tests/`) and drop MRN.
3. **QRL's transition loss also shapes the encoder.** We drop T, because we have no action at the score. We keep the global push and the
   local constraint, so the encoder is shaped by those two terms only. This is a fidelity caveat.
4. **HILP's distance is discounted (γ 0.99) and optimistic (expectile 0.95).** For reward −1 the fixed point is about (1 − γ^d)/(1 − γ).
   This is our derivation, not a quote. The read-out therefore itself flattens with range: at d = 40 macro-steps the marginal step is worth
   γ^40 = 0.67 of a near one. This matters for a "flat distance" test, so it is stated in the pre-registration.
5. **The papers' training lengths are 2e5 to 1e6 steps; we cap at 3e5 steps or 200 minutes per head.** Both are logged, so a shortfall
   is visible.

## 3. Adaptations (every one)

| item | paper | here | why |
|---|---|---|---|
| input | raw state / pixels | frozen level-2 latent h = level-2 encoder(level-1 state), D = 384 (AntMaze) / 192 (FourRoom), standardised with training mean/sd | the planner's score space |
| time step | env step | one planner macro-step = 2 level-1 steps (the plain model's stride); every level-1 phase used | the planner's units |
| CRL critic | φ(s,a)ᵀψ(g) | φ(s)ᵀψ(g) | no action at the plan end |
| CRL size | offline: (1024,1024) -> 16, batch 1024, lr 3e-4, NCE-binary, mean BCE | same | – |
| CRL twin critics | offline code: 2 | 1 | score only, no actor |
| CRL read-out | none | softplus(−f) | ours |
| QRL head | IQE 64 x 32 after encoder (512,512) -> 128 and projector (512,) -> 2048 | same (our re-implementation) | – |
| QRL φ | −softplus(15 − d, β 0.1) online | offset = max(15, 2 x longest training episode in macro-steps), β 0.1 | the code's rule, offset > most true distances |
| QRL λ | init 0.01, softplus, lr 1e-2, ε 0.25, step cost 1 | same | – |
| QRL batch, lr | online 256, 1e-4 (maze2d 4096, 5e-4) | 1024, 1e-4 | ours, between the two settings |
| QRL T, policy, 2 critics | yes | no | V only |
| HILP | two φ (512,512,512) GELU+LN -> 32, γ .99, τ .95, EMA .005, batch 1024, lr 3e-4, goals .625 future / .375 random | same, incl. the code's min/mean target trick | – |
| HILP planning | midpoint search over dataset states | none (H-JEPA's gradient planner does the search) | only the score changes |
| steps | 2e5 to 1e6 | 3e5 or 200 min, whichever first | budget |
| planner score | – | POSCOST form, W 1, p 2, added to the latent cost | identical to the privileged reference |

## 4. Code (`/scratch/js16012/baselines/distance/`)

- `heads.py`: CRLHead, QRLHead (with `iqe_maxmean`) and HILPHead. Each has `.distance(s, g)` on raw latents. `load_head` freezes the
  parameters; gradients still flow to the inputs, so the gradient planner can use the term. Torch only, with no H-JEPA import.
- `build_cache.py`: level-2 latents at every level-1 step of a split, from the level-1 caches. It asserts that the fd2 twin's level-2
  encoder hash equals the model's.
- `train_heads.py`: one head per process. The time unit is the macro-step. It writes `head.pt` and `head.pt.json`:
  - config and losses;
  - validation numbers: Spearman with the true macro-step count for the head and for the planner's own squared latent distance, and the
    flatness share "cost one macro-step before the goal / cost at the start" for goals 4 and 8 macro-steps ahead;
  - parameter count, FLOPs per distance call, and wall time.
- `patch/apply_distcost.py`: inserts the hook after the POSCOST block, anchored on POSCOST's last line. It does a dry run by default,
  makes a backup, is idempotent, and refuses if the anchor is not found exactly once. `patch/distcost_vs_torch_6dcff241.diff` is the
  resulting diff against Torch's current file.
  - The hook reads `DISTCOST` (head path), `DISTCOST_KIND`, `DISTCOST_W` (it is a no-op unless the weight is set and non-zero),
    `DISTCOST_POW`, `DISTCOST_LEVEL` (default 2), `DISTCOST_ONLY` and `DISTCOST_LIB` (path of heads.py).
  - It prints "distance head:" and "distance cost:" once per run.
- `ledger.py`: the compute row per run (section 5).
- `tests/test_heads.py`: written, not run (no torch on the login node). It covers:
  - IQE against a brute-force union length, the triangle inequality, and d(x, x) = 0;
  - losses and gradients, and gradient flow to the inputs with frozen parameters;
  - the λ ascent direction;
  - save/load and a kind-mismatch check;
  - the sampler (same episode, same phase, inside the episode);
  - the hook block: unset or weight 0 gives an unchanged cost, and with plan end = start the term equals the start latent cost exactly.
  The smoke job runs these tests first.
- Kit: `kit/jobs/*` and `kit/build_kit.sh` -> `/scratch/js16012/burst_kit/dist_ship/` (see its README.md and PASTE.txt).

Static checks done on Torch: `py_compile` of every Python file; `bash -n` of every script; Hydra composition of the three evaluation
configs with the exact overrides (no torch); the patcher run on a COPY of Torch's solver (patched, idempotent, compiles); and the chain in
`DRY=1` against a fake Bursting tree.

## 5. Compute ledger

One row per method, environment and task set (normal / far). The same rows feed one success-vs-planning-compute scatter.

- **Planning FLOPs per episode** (`ledger.py`, analytic, from the planner's own `planning_compute.json` per planner seed):
  - For each solve record: `sum(n_iters) x num_samples x (horizon x F_pred(level) x 3 + F_score)`. Gradient search costs about 3x a
    forward pass (forward + backward).
  - F_pred is one predictor call at batch 1 (torch FlopCounterMode, as `h_jepa/diag_flops.py`). Torch Nov 29 values for level 2:
    AntMaze 21.7 MFLOP, FourRoom 10.0 MFLOP.
  - F_score with a head is 3 x F_head (plan end, forward + backward) + 1 x F_head (start, no grad) per candidate per iteration. It is 0
    for the plain model and the length loss.
  - The total is divided by the number of episodes (`num_episodes` in metrics.yaml).
  - Example: a plain AntMaze p42 run has 3300 records. Level 2 uses 200 samples, horizons 2-9, and about 998 iterations per episode.
  - The measured check is planner wall-clock per episode (the same records).
- **For every method:**
  - Heads: run automatically at the end of each evaluation job (`results/<twin>/<tag>_dc_<kind>/ledger.json`).
  - Plain, length loss, residual and both, normal and far goals: run `ledger.py --model <twin> --run <results dir> --method <name>` without
    `--head` on their existing result dirs. Torch has `planning_compute.json` for all of them (FourRoom far = `cpu_c3`). This is a CPU job,
    to submit later, not on the login node. Far goals have their own budgets (FourRoom `eval_budget=322`), so far rows are separate rows.
- **Extra parameters:**
  - Head: parameters used by the planner (HILP: φ1 only; the trained count is also logged).
  - Length loss: `dur_head` parameters (`ledger.py --train_dirs`).
  - Residual and both: none beyond plain (the residual is a parametrisation).
- **Training GPU-hours:**
  - Head: `train_seconds / 3600 / 3` (three heads share one GPU), plus that environment's cache build (logged in the job).
  - Length loss: from epoch-checkpoint times on Torch, length-loss run minus plain run:
    - AntMaze `l2o_fixed2` 4483 s vs `l2o_rand_uni` 4506 s (+0.01 h);
    - FourRoom 5902 s vs 6893 s (+0.28 h, likely packing noise).
    These were packed Torch GPU jobs, so they are upper bounds on the per-arm time.

## 6. Kit, packing and GPU-hours (Cloud Bursting, DL account; estimates, not measured on Bursting)

Units:
- 4 training units (FourRoom s42, AntMaze s42 / s43 / s44) x 3 heads = 12 heads.
- 12 evaluation units per block (normal, far). One unit = one head x 3 planner seeds packed on one GPU.

| block | jobs | packing | GPU-h |
|---|---|---|---|
| smoke | 1 | every path at tiny size, all 4 training units | ~1 |
| train | 1 | all 12 heads at once on one A100 (~1.5 GB of latents each for AntMaze); each head capped at 3e5 steps or 420 min | ~4-8 (limit 10 h) |
| eval, normal | 5 | first-fit decreasing by estimate (AntMaze 3.5 h, FourRoom 2.5 h per unit), up to 10 h of units per job, run one after another | ~39 |
| far (approved) | 6 | the same (AntMaze 5 h, FourRoom 3.5 h per unit) | ~55.5 |
| **total** | **13** | | **~100-104** |

A unit that a job does not finish is resubmitted by re-running the chain; finished planner seeds are skipped.

## 7. Pre-registration

`/scratch/js16012/tmp/bypass/distbase_prediction_dec11.md` (written before any run).
