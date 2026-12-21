# Pre-registration, Dec 13 2026: T2G replica in our harness; our recipe ("both") vs T2G; QRL and T2G added to "both"

Written before any GPU job of this study was submitted (CPU smoke job 26515010 only). Results are appended below the line at the end;
nothing above it is edited after the first GPU submission.

## Source paper (read Dec 13 from arXiv HTML 2611.05847, Yu & Ye, "Time-to-Goal")

- Metric (Eq. 9): d(z_a, z_b) = alpha * ||f(z_a) - f(z_b)||_2, alpha = softplus(raw) init 1, norm lower-bounded by 1e-6 before scaling.
  f = [Linear 256, LayerNorm, GELU] x 2 + Linear -> 256, dropout 0. 0.18 M parameters. Symmetric.
- Loss (Eq. 12): E[max(0, m + d(z_t, z_{t+k}) - d(z_t, z_{t+k+Delta}))], m = 1.
- Sampling: clips of T_clip model steps (24 AntMaze/FourRoom, 16 Push-T/Cube), K = min(K_max, T_clip - 1), K_max 23 / 15; k ~ U{1..K-2},
  gap e ~ U{2..K}, k_far = min(k + e, K), anchor t ~ U{0..T_clip-1-k_far}; one triple per clip, batch 128, AdamW lr 5e-5, wd 1e-3,
  grad-norm clip 1.0, 5 epochs. Only f and alpha are trained.
- Planner use: REPLACES the Euclidean goal cost (no weight, not squared). Last-n cost over the final n predicted states (n = 2 AntMaze,
  FourRoom, Push-T; n = 1 Cube). Gradient planner (AdamW), receding horizon. Frozen flat LeWM (one model step = 5 env steps).
- Tasks: the H-JEPA (2610.06805) tasks: 50 tasks per env, budgets FourRoom 210, AntMaze 350, Push-T 90, Cube 30 env steps; seeds 42/43/44.
- Paper numbers (success %, mean over 3 seeds):

| method (paper) | AntMaze | Cube | FourRoom | Push-T | avg |
|---|---|---|---|---|---|
| LeWM flat, Euclidean | 18.0 | 32.0 | 40.7 | 40.0 | 32.7 |
| LeWM + T2G last-n | 58.7 | 63.3 | 78.7 | 51.3 | 63.0 |
| H-JEPA 2 levels (their run) | 39.3 | 47.3 | 81.3 | 45.3 | 53.3 |
| H-JEPA 3 levels | 73.3 | 60.0 | 96.0 | 17.3 | 61.7 |

  Our eval configs use the same task files and budgets (ant expert_grid_d3_n50 / 350, fourroom cross2_goal75 / 210, pusht offset 75 / 90,
  cube offset 20 pickup / 30).

## Our replica ("plain + T2G") and its adaptations

Code: `/scratch/js16012/baselines/distance_t2g` (copy of the Dec 13 snapshot; new head kind `t2g` in heads.py, clip sampler `Clips`
and the T2G optimiser in train_heads.py; unit tests in tests/test_heads.py). Planner hook: the unchanged DISTCOST block of Torch
`hierarchical_solver.py`, `DISTCOST_LIB` = the copy's heads.py.

Adaptations (stated with every number; label "T2G adapted to our hierarchical H-JEPA"):
1. Latents: our level-2 states h_t = level-2 encoder(level-1 state t), at every level-1 step (build_cache.py), of each model's own
   training split; not flat LeWM latents. Dims: AntMaze 384, others 192 (the same dims as the paper's LeWM latents, by coincidence of
   architecture). Inputs are standardised with the training mean/sd (as every head in the kit); the paper uses raw latents.
2. Time unit: one level-1 step = one LeWM model step = 5 env steps, so T_clip, K_max and offsets are the paper's in env time. Our level-2
   planner moves in macro-steps of 2 level-1 steps (held-length-2 twins `_fd2`).
3. Planner: our two-level planner; the T2G metric scores only the TOP (level-2) plan; level 1 keeps its own latent L2 to the level-2
   subgoal. The paper's planner is flat.
4. Cost: replace mode (`DISTCOST_ONLY=1`), unsquared (`DISTCOST_POW=1`), on the level-2 plan END only (last-1; the hook and our configs use
   cost_last_n 1 at level 2). The paper uses last-2 except on Cube. The hook multiplies the term by a per-task constant (start latent cost /
   start head distance, no gradient); in replace mode this only rescales the cost, so it does not change which plan is best.
5. Epochs: "5 epochs" read as 5 passes over all clip start positions of the training split (sliding windows, drop last), i.e.
   5 * n_clips / 128 steps. The paper does not give its step count.
6. Training seed 42 for the head and the world model; planner seeds 42/43/44.

## Runs (training seed 42; 3 planner seeds packed per GPU)

| arm | model (twin `_fd2`) | head | cost | tasks |
|---|---|---|---|---|
| plain | `*_l2o_fixed2` | none | latent L2 | REUSED (existing) |
| plain + QRL | `*_l2o_fixed2` | QRL (Bursting) | add, W 1, pow 2 | REUSED (Bursting; c6 Torch 26500566) |
| a. plain + T2G | `*_l2o_fixed2` | T2G (new) | replace, pow 1 | 4 normal |
| b. both | `*_l2o_fact_uni_resid` | none | latent L2 | REUSED (existing, all cells) |
| c. both + QRL | `*_l2o_fact_uni_resid` | QRL (new, snapshot defaults, K = 2) | add, W 1, pow 2 | 4 normal + 3 far |
| d. both + T2G | `*_l2o_fact_uni_resid` | T2G (new) | replace, pow 1 | 4 normal (budget permitting) |

Far sets: AntMaze `ant_l2_seg_d5` (5 cells), `ant_l2_seg_c6` (6 cells, beyond the 5-cell training horizon), FourRoom 3 doors
(`fourroom_l2_seg` + `fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt`, `goal_offset_steps 92`, `eval_budget 322`, = `cpu_c3` on Torch).

Reference numbers (planner seeds 42/43/44):

| task | plain | plain + QRL | both |
|---|---|---|---|
| AntMaze normal | 50/38/38 = 42.0 | 84/82/82 = 82.7 | 80/66/72 = 72.7 |
| FourRoom normal | 64/68/70 = 67.3 | 100 | 100/100/100 = 100 |
| Push-T normal | 44/32/36 = 37.3 | (llqrl, pending) | 44/42/44 = 43.3 |
| Cube normal | 40/48/46 = 44.7 | (llqrl, pending) | 62/58/72 = 64.0 |
| AntMaze 5 cells | 8/10/8 = 8.7 | 66/68/72 = 68.7 | 32/30/24 = 28.7 |
| AntMaze 6 cells | 2/6/6 = 4.7 (Bursting) | 54/60/62 = 58.7 | 8/2/8 = 6.0 (Bursting) |
| FourRoom 3 doors | 2/2/0 = 1.3 | 48/46/42 = 45.3 | 74/60/70 = 68.0 |

## Statistic

Paired task bootstrap (10,000 draws over the 50 tasks, same task file for both arms, paired by task index); per task the success averaged
over the 3 planner seeds of each arm. Report mean difference and 95% percentile interval. (Percentile intervals undercover at small n;
read borderline cells with care.)

## Verdicts (fixed now)

V1. Replica fidelity. plain + T2G minus plain:
  - "T2G works in our harness" if >= +10 points with the interval excluding 0 in BOTH AntMaze and FourRoom (the two envs with the flat
    goal-distance problem, which the paper also diagnoses).
  - Push-T and Cube: reported; the paper gains +11 (Push-T) and +31 (Cube) over flat LeWM, but our plain hierarchy has no flat-distance
    problem there (Dec 5-11), so I do not require a gain.
V2. Positioning, per env: both minus plain + T2G. "Recipe better" >= +5 with interval excluding 0; "T2G better" <= -5 with interval
    excluding 0; else "tie". Also the 4-env average of both vs plain + T2G, and both vs the paper's own T2G numbers (different base model:
    descriptive only).
V3. QRL on top of the recipe, per task set: both + QRL minus both. "Improves" >= +5 with interval excluding 0; "hurts" <= -5 with interval
    excluding 0; else "no change". Primary cells: AntMaze normal and the three far sets (FourRoom normal is at 100).
    Secondary: both + QRL minus plain + QRL (does the recipe still add anything once QRL is in the score?), same thresholds.
V4. both + T2G minus both, same thresholds as V3 (if run).
Head quality reported for every head: val Spearman (head vs true macro-steps) and the planner's latent Spearman; flatness share one step
before the goal (N = 4, 8); T2G-style long-offset ranking accuracy (k = K-4..K, Delta = 1) for head and latent; the paper reports
Euclidean 53.4 -> T2G 67.7 % (AntMaze) and 50.3 -> 61.5 % (FourRoom).

## My predictions (before results)

- plain + T2G: AntMaze 55-75 (gain over 42; below plain + QRL 82.7, since T2G is supervised only to 23 level-1 steps and is symmetric;
  normal AntMaze goals are ~16 level-1 steps away, so it covers the task range). FourRoom 85-100. Push-T 30-45 (no gain; replace mode
  removes the latent L2 that already works there, a risk). Cube 35-55 (horizon 2, little to fix). V1 passes.
- V2: AntMaze tie or recipe slightly better (72.7 vs ~65); FourRoom tie (both at 100); Push-T tie; Cube recipe better (64 vs ~45).
  4-env average: both 70.0 vs plain + T2G ~60-65. Both are above the paper's T2G average 63.0 only through FourRoom and Cube, and the paper's
  base model differs.
- both + QRL: AntMaze normal 78-88 (improves over 72.7: QRL fixes the far-distance score that the length loss only works around);
  5 cells 55-75 (improves over 28.7 by a lot); 6 cells 35-60 (improves over 6.0); FourRoom 3 doors 65-85 (no change or improves over 68.0);
  FourRoom normal 100; Push-T 38-48 (no change); Cube 55-70 (no change). Relative to plain + QRL: roughly equal in AntMaze (redundant there),
  better on FourRoom 3 doors (recipe 68 vs QRL 45 alone: the two help different things there).
- both + T2G: AntMaze 70-85, FourRoom 100, Push-T / Cube as plain + T2G or slightly better.

Budget: about 50 Torch GPU-hours. Heads: one GPU job for 8 T2G heads + caches (about 1-2 h), one for 4 QRL heads (up to 400 min).
Evals: 15 units x about 1.5-2.5 h.

----
## Results (appended after the runs)

(The results section above stays empty until phase-1 results exist; this addendum is inserted before any phase-2 job was submitted.)

## ADDENDUM (Dec 13 2026, ~20:30 EST, before any phase-2 job): phase 2, QRL under reduced data coverage

Question: do the world-model fixes (length loss, residual) help a learned quasimetric when its training data is thin?

- Env: AntMaze, training seed 42 (world models and heads), planner seeds 42/43/44.
- Coverage: QRL head trained on 100% / 25% / 10% of the TRAINING episodes of `l3cache/l1_train.pt`. Subset = the first ceil(f * n)
  episodes of `np.random.default_rng(0).permutation(n)` over the cache's episode list (`train_heads.py --ep_frac f --ep_seed 0`,
  `episode_subset`). The cache order is the same for every AntMaze model, so every model gets the same episodes, and 10% is inside 25%.
  The kept episode ids are stored in each head's json. The head's input standardisation uses only the kept states. Validation (Spearman,
  flatness) uses the full validation split.
- Head: QRL, snapshot defaults (lr 1e-4, batch 1024, 3e5 steps or 400 min), as phase 1.
- Models (twins `_fd2`): (i) plain `l2o_fixed2`; (ii) both `l2o_fact_uni_resid`; (iii) residual only `l2o_fact_fixed2_resid`; (iv) length loss
  only `l2o_rand_uni`.
- Reused: plain 100% = the Bursting head and its evaluations (normal 82.7, 5 cells 68.7, 6 cells 58.7); both 100% = phase-1 run c (same
  code, f = 1); length loss 100% = the llqrl study's head and evaluations (`results/l2o_rand_uni_fd2/{ant_l2_seg,ant_l2_seg_d5}_dc_qrl`), if they
  finish; otherwise run here.
- New heads (one GPU job): plain 25/10, both 25/10, residual 100/25/10, length loss 25/10 (9 heads).
- Evaluations: `ant_l2_seg` and `ant_l2_seg_d5` for each new head (18 units, 3 planner seeds packed per GPU). `ant_l2_seg_c6` is NOT submitted
  (budget); it would add about 10 units x 2 h.
- No-head references (seed 42): plain 42.0 / 8.7, both 72.7 / 28.7, residual 51.3 / 5.3, length loss 51.3 / 4.7 (normal / 5 cells).
- Diagnostics: each head's val Spearman (head vs true macro-steps) and the latent Spearman. The first-plan landing rate is NOT logged: the
  existing measure (`diag_farplan2.py`) is a separate offline job per model, not a by-product of the evaluation; not cheap.
- Results tag: `results/<twin>/<cfg>_dc_qrl_f<pct>`.

Projected cost: training about 6 GPU-h (one job, 9 heads, up to 400 min); evaluations 18 units x about 1.5-2.2 h = about 32 GPU-h.
Total about 38 GPU-h (within the 40 GPU-h phase-2 budget).

Statistic: as above (paired task bootstrap, planner-seed mean per task). "Degradation" of an arm at coverage f = success(100%) - success(f).

Verdicts (fixed now):
- P1 (QRL needs coverage): plain+QRL at 10% is >= 10 points below plain+QRL at 100% on the 5-cell set (interval excluding 0). If not, the
  coverage axis does not stress QRL here and P2 is uninformative.
- P2 (world-model fixes help thin-data QRL, main test): at 10% coverage, both+QRL minus plain+QRL >= +10 points with the interval excluding 0,
  on the 5-cell set (primary) and on the normal set (secondary). Also report the same gap at 100% and 25%: "degrades less" = the 10% gap
  exceeds the 100% gap by >= 10 points.
- P3 (which fix): the same contrast for residual-only+QRL and length-loss-only+QRL vs plain+QRL at 10%, same thresholds; reported, no
  combined claim unless each passes.

My prediction: P1 holds on 5 cells (QRL 100% 68.7 -> 10% about 40-55; normal 82.7 -> 70-80). P2: at 10% both+QRL is above plain+QRL by about
10-20 points on 5 cells (the length loss's bigger moves and the residual still carry the plan where the head is weak), about +5 at 100%.
So "degrades less" passes narrowly or not; I give it about 50%. P3: residual-only and length-loss-only each sit between plain and both;
neither passes alone.

---

## New pre-registration, Dec 17 2026 (written before submission): FourRoom far (3 doors) follow-ups

Written by the baseline-matrix agent before any job of this block was submitted. The text above is unchanged.

Known results (training seed 42, far_c3, 50 tasks, planner seeds 42/43/44):
- both, no head: 68.0 (74/60/70). plain, no head: 1.3 (2/2/0).
- both + QRL, added to the model cost (weight 1, power 2): 62.7 (58/58/72).
- both + T2G, replaces the model cost (weight 1, power 1): 99.3 (100/100/98).
- plain + QRL, added (Bursting head): 45.3 (48/42/46). plain + T2G, replace: 39.3 (40/40/38).

The comparison "both + T2G 99.3 against both + QRL 62.7" changes two things at once: the head and the way the head enters the cost.

### A. QRL in replace mode

Runs (training seed 42, far_c3, 50 tasks, planner seeds 42/43/44, one planner seed per job):
- A1 (primary): both model + its existing QRL head (`distheads_t2g/fourroom_l2o_fact_uni_resid/qrl`), DISTCOST_ONLY=1, DISTCOST_POW=1, weight 1. The T2G settings with the QRL head.
- A2: the same with DISTCOST_POW=2.
- A3: plain model + its existing QRL head (`burst_results/distheads/fourroom/s42/qrl`), DISTCOST_ONLY=1, DISTCOST_POW=1.

Statistic: per task, the mean success over the three planner seeds. Paired bootstrap over the 50 tasks (10,000 resamples), 95% percentile interval of the difference of means.
- D1 = (both + QRL replace, A1) - (both + QRL added).
- D2 = (both + T2G replace) - (both + QRL replace, A1).

Verdicts (fixed now):
- "Replace mode accounts for the gap": D1 >= +15 points with an interval that excludes 0, and D2 < +10 points or an interval that includes 0.
- "The head accounts for the gap": D2 >= +15 points with an interval that excludes 0, and the D1 interval includes 0 or D1 < +10.
- "Both contribute": D1 >= +10 and D2 >= +10, both intervals excluding 0.
- Anything else: no clear attribution; report the numbers only.
- A2 against A1 is reported without a verdict (a difference of 10 points or more with an interval excluding 0 = the power matters in replace mode).
- A3 is reported beside plain + QRL added (45.3) and plain + T2G replace (39.3), without a verdict.

My prediction: replace mode is most of the gap. A1 = about 85 (70 to 98). A2 within 10 points of A1. D1 is about +20; D2 is about +10 to +15, so I expect "both contribute" or "replace mode accounts for the gap", with about 35% for each and 30% for the rest. A3 = about 40 to 55 (near the two existing plain rows). Reason: the both model's own goal cost is nearly flat at far goals, and with power 2 the added QRL term is dominated near the start by the model term; T2G alone gives a clean ordering. If this is right, QRL alone gives most of that ordering too.

### B. Training seeds 43 and 44 for the T2G result

Runs: T2G heads trained on each model's own training-split level-2 latents (same recipe as seed 42: clip 24, 5 epochs, hindsight goals; no evaluation trajectory), for `fourroom_l2o_fact_uni_resid_ts43`, `_ts44`, `fourroom_l2o_fixed2_ts43`, `_ts44`. Evaluation at far_c3, planner seeds 42/43/44, replace mode (ONLY=1, POW=1): both + T2G and plain + T2G at each training seed. No-head rows: plain ts43 1.3, plain ts44 0.0 and both ts44 70.7 exist (Bursting, `burst_results/.../far_c3`); both ts43 no head is missing and is run here. No QRL heads exist for training seeds 43/44, so both + QRL added is not run for them.

Verdicts (fixed now):
- "The T2G result on the both model replicates": both + T2G >= 90 at training seed 43 and at training seed 44.
- "The world-model changes matter under T2G": both + T2G minus plain + T2G >= +30 points at each of the two new seeds (interval over tasks excluding 0).

My prediction: both + T2G = 90 to 100 at each seed; plain + T2G = 25 to 55 at each seed; both verdicts hold. Probability about 70% for both together (seed 44 of the plain model was weak in other tests, so plain + T2G there can be lower).

Cost estimate: 24 evaluation units of 10 to 60 minutes, about 12 to 15 GPU-hours. Head training on CPU.
