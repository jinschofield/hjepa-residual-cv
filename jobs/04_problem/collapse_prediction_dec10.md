# Collapse up the hierarchy: prediction filed before any run (Dec 9, 18:10 ET)

Script: `collapse_dec10.py` (CPU, frozen checkpoints, nothing trained, validation data only).
Outputs: `collapse_dec10_<env>_<part>.json`; table `collapse_dec10_table.py`.

## Models
- Level 1, plain: the frozen level 1 inside `<pre>l2o_fixed2` (the level that made the level-1 cache). One training seed.
- Level 1, residual: `<env>_lewm_resid` (latest epoch file). One training seed. Different training run from the plain level 1.
- Level 2, plain: `<pre>l2o_fixed2{,_ts43,_ts44}`. Level 2, residual: `<pre>l2o_fact_fixed2_resid{,_ts43,_ts44}`.
- Level 2 and level 3 of the three-level model `<pre>l3_fixed2` (seed 42; plain only; its level 2 is the stride-based `hjepa_l2`, not the segmented level 2 above). No residual level 3 exists.
- Environments: FourRoom, AntMaze, Push-T, Cube (Scene level 2 only, seed 42, not counted).

## Expectation
Plain: the state dependence of the predictor (B i-iii) falls from level 1 to level 2 (and 3), while the state
representations (A) do not collapse as much. The residual restores B at level 2.

## Measures (per level, per model; median over training seeds where there are three)
- A1 effective rank: participation ratio and entropy rank of the covariance spectrum of real states.
- A2 probe R2: ridge (standardised, lambda 10) from the state to the task state, fitted on 80% of validation episodes, scored on 20%.
  FourRoom and AntMaze: xy. Push-T: block xy, cos and sin of block angle. Cube: block position and orientation.
- A3 distinctness: ||s(t+1) - s(t)|| for real states one level-1 step apart, over the median distance of random state pairs.
- B1 progress kept: a real state pushed t = 0.1 of the way to a far real state, true action, one step:
  <step(s + d, a) - step(s, a), d> / <d, d>.  (t = 0.25 also stored.)
- B2 Jacobian: (a) finite-difference state gain = ||step(s + e u_s, a) - step(s, a)|| / (e ||u_s||) and action gain likewise, with
  u_s, u_a data-shaped (difference of two random real states / actions); the Jacobian ratio = state response / action response for
  data-sized input changes; (b) full autograd Jacobians on 24 states: median singular value of d step/d s, ||d step/d s||_F, ||d step/d a||_F.
- B3 action-only R2: ridge R2 of the predictor's output step(s, a) on real (s, a) from a alone, and from (s, a); same on the true next state.
- C overshoot: ||step(s, m + k (a - m)) - s|| / median true step, k = 2, 4 (m = action mean; level 1: raw normalised action blocks).

## Pass / fail rules (four counted environments: FourRoom, AntMaze, Push-T, Cube)
- P1, plain dynamics collapse from level 1 to level 2: in at least 3 of 4 environments, plain level-2 progress kept (t = 0.1)
  is at most 0.5 x plain level-1 progress kept, AND plain level-2 action-only R2 (of the predictor's output) is at least
  plain level-1 action-only R2 + 0.20.
- P2, states collapse less than dynamics: in at least 3 of 4 environments, the relative drop of the probe R2 from level 1 to
  level 2 (plain, 1 - L2/L1) is smaller than the relative drop of progress kept (1 - L2/L1), and plain level-2 probe R2 >= 0.5.
- P3, the residual restores the dynamics at level 2: in at least 3 of 4 environments, residual level-2 progress kept >= 0.7 and
  >= 2 x plain level-2, AND residual level-2 action-only R2 <= plain level-2 action-only R2 - 0.20.
- P4 (secondary, not in the verdict): in the three-level model, plain level-3 progress kept <= its level-2 progress kept in
  every environment that has a level 3.
- Verdict: PASS if P1, P2 and P3 hold. PARTIAL if P1 and P3 hold and P2 fails. FAIL if P1 or P3 fails.
- C is reported, not ruled on. Known from Dec 6: plain level-2 4x move 1.1-1.6, residual 0.2-1.1.

## Addendum D (filed Dec 9, ~18:45 ET, before any D run): is the latent geometry better learned with the residual?
Script `collapse_dec10_dist.py` (CPU, nothing trained), output `collapse_dec10_dist_<env>_<part>.json`, table `collapse_dec10_dist_table.py`.
- Models. Level 2: plain `<pre>l2o_fixed2` vs residual `<pre>l2o_fact_fixed2_resid`, seeds 42/43/44; the level-2 states are the level-2
  encoder applied to every level-1 state of each validation episode (the top level has its own encoder, so its geometry can differ from
  level 1). Level 1: the official level 1 (inside `<pre>l2o_fixed2`) vs the single-level residual model `<env>_lewm_resid` (one seed each;
  all four exist on Torch; AntMaze residual is the latest epoch file, epoch 6, run not marked DONE), whole validation episodes from pixels.
  Push-T uses the training split (its validation split has 21 episodes).
- D1 temporal: within real trajectories, Spearman(||z_i - z_j||, |i - j|) over pairs up to the trajectory length (level-1 step units);
  also within short gaps (|i - j| <= 2 level-1 steps = one level-2 segment) and long gaps (> 6 level-1 steps = more than 3 segments).
- D2 spatial: Spearman(||z_i - z_j||, true distance) over random state pairs. FourRoom: geodesic through the doors (all doors open; only
  frames whose episode has no closed door) and Euclidean xy. AntMaze: BFS over the OGBench medium maze cells x 4 (geodesic) and Euclidean xy.
  Push-T: pose distance sqrt(|d agent xy|^2 + |d block xy|^2 + (50 x d angle)^2) (block-only also stored). Cube: sqrt(|d pos|^2 + (0.05 x d yaw)^2), yaw wrapped (amended before the D run: the quaternion has a sign ambiguity).
- D3 local metric: for 2000 states, mean overlap of the 10 nearest neighbours in latent space with the 10 nearest in true space
  (geodesic where available, geodesic + 0.001 x Euclidean as tie-break in AntMaze).
- Rule (level 2, D1 = all-gap Spearman, D2 = geodesic / pose Spearman, median over seeds, four counted environments):
  PASS if residual >= plain + 0.05 on BOTH D1 and D2 in at least 3 of 4 environments.
  FAIL if residual < plain on D1 or on D2 in 2 or more environments. Otherwise INCONCLUSIVE.
  Level 1 and D3: same comparison reported, not ruled on.
