# Pre-registration: learned-distance baselines vs the length loss (written Dec 11 2026, before any run)

## Setup

- Frozen PLAIN H-JEPA, training seed 42: AntMaze `l2o_fixed2`, FourRoom `fourroom_l2o_fixed2`.
- Planner seeds 42 43 44. Normal task sets `ant_l2_seg` and `fourroom_l2_seg`; optional far sets `ant_l2_seg_d5` and FourRoom `far_c3`.
- One learned distance per head. Heads: CRL (state-only contrastive critic, read-out −log σ(f)), QRL (IQE quasimetric) and HILP (Hilbert
  distance). Each is trained on training-split level-2 latents only.
- Each head is added to the planner's goal score exactly as POSCOST was: weight 1, squared distance, scaled to equal the latent cost at the
  search start.
- Design: `/scratch/js16012/baselines/distance/DESIGN.md`. Label: "adapted to H-JEPA latents".

## Reference numbers (seed 42, mean of planner seeds 42/43/44, already on Torch)

| | plain | length loss (LL) | POSCOST (privileged) |
|---|---|---|---|
| AntMaze normal | 42.0 | 51.3 | 87.3 |
| FourRoom normal | 67.3 | 98.0 | 100 (planner seed 42, CPU) |

LL gain at seed 42: AntMaze +9.3, FourRoom +30.7. These are the gains to be recovered. The 3 x 3 means are AntMaze +29.1 and
FourRoom +18.7.

## Measure

- **Share of the LL gain recovered** = (head − plain) / (LL − plain), on the mean over the three planner seeds.
- **"Recovers"** = share ≥ 0.5. **"Fully recovers"** = share ≥ 0.9. **"Does not recover"** = share < 0.25.
- Noise: 50 tasks per planner seed and 3 seeds give 150 episodes. The binomial SE of a mean near 50% is about 4 points.
  - AntMaze's LL gain at seed 42 (+9.3) is only about 2 SE, so an AntMaze share is noisy. The AntMaze decision is therefore stated on
    absolute points as well: a head "recovers" in AntMaze if it is ≥ plain + 9 (≥ 51.0).
  - FourRoom's gain (+30.7) is about 6 SE.

## Prediction of the flat-distance account

The account: far from the goal the planner's latent distance goes flat, so the gradient search stalls and plans stop short. The length
loss works around this; a distance that keeps measuring at range fixes it directly (POSCOST did).

- **P1.** At least one learned head recovers (share ≥ 0.5) in BOTH AntMaze and FourRoom.
- **P2.** The head whose validation read-out is least flat recovers the most. Flatness = cost share one macro-step before a goal 8
  macro-steps ahead, from `head.pt.json`; the planner's latent sees about 0.62-0.71.
  - The prediction is QRL ≥ HILP ≥ CRL in share, because QRL's distance is undiscounted.
  - HILP's discounted read-out (γ 0.99, about (1 − γ^d)/(1 − γ)) itself flattens with range. CRL's −log σ(f) saturates near 0 for close
    pairs and is only about linear far away.
- **P3.** Any head whose validation flatness share is ≥ 0.6 (as flat as the planner's latent) does NOT recover (share < 0.25). This is the
  falsifiable core: if such a head recovers anyway, the gain does not come through range-faithful distance.
- **P4.** Every head costs extra compute, which the length loss does not:
  - Training: head GPU-hours > 0.1 per environment. The LL extra training is ≈ 0 to 0.3 GPU-h (epoch times, packing noise).
  - Planning: FLOPs per episode ≥ 1.03 x plain, from the head term at every candidate and iteration.
  - Parameters: ≥ 0.5 M extra. LL adds only `dur_head`.
- **P5 (optional far block).** Far goals: plain AntMaze 8.7 / FourRoom 1.3; LL 4.7 / 0.7 (no gain); residual 5.3 / 24.0; both 28.7 / 68.0.
  - The account predicts that a head which recovers on normal goals also beats plain on far goals by ≥ 10 points in at least one env.
    LL does not, so this is a place where the head should do better than the length loss.
  - If no head beats plain by ≥ 10 on far goals while one recovers on normal goals, the far-goal failure has another cause (for example
    imagined plan ends off the training manifold at range).

## What refutes what

- **P1 fails** (no head recovers in either env) but POSCOST did. Then the learned distances do not carry the range information the planner
  needs from imagined states. Read the head's flatness:
  - if it is flat, the heads failed to learn range, and the account stands;
  - if it is not flat but there is still no gain, the account is weakened. Range-faithful distance on real states is not enough on
    imagined plan ends.
- **P3 fails.** A flat head recovers, which contradicts the account.
- **P4 fails.** The claim "the length loss gets a similar gain with ~no extra planning compute" loses its compute contrast.

## Claim template for the DL report (fill in after results)

"Adapted learned goal distances (CRL / QRL / HILP on frozen H-JEPA latents) recover X% / Y% / Z% of the length-loss gain in AntMaze /
FourRoom at +A GPU-h training and +B% planning FLOPs per episode. The length loss gets its gain with no extra planning compute."

## Addendum, Dec 11 (same day, before any run): scope widened by the user

AntMaze heads and evaluations now run at training seeds 42, 43 and 44; FourRoom stays at seed 42 only. This applies to both the normal and
the far blocks. The AntMaze decision moves to the 3 x 3 mean, which replaces the seed-42-only AntMaze rule above.

AntMaze normal reference (planner seeds 42/43/44 per training seed, Torch):

| training seed | plain | LL | POSCOST |
|---|---|---|---|
| 42 | 42.0 | 51.3 | 87.3 |
| 43 | 43.3 | 72.7 | 79.3 |
| 44 | 20.0 | 68.7 | 83.3 |
| mean | 35.1 | 64.2 | 83.3 |

- **AntMaze share** = (head − 35.1) / (64.2 − 35.1), on the 3 x 3 mean. "Recovers" = share ≥ 0.5, i.e. head ≥ 49.7.
- **AntMaze per-seed share** is reported, but the verdict is on the mean.
- **FourRoom** is unchanged: training seed 42, plain 67.3, LL 98.0.
- **Far goals, AntMaze training seeds 43/44.** The plain / LL / residual / both baselines for these seeds ran on Bursting (hier wave 1,
  `hb_*`), not on Torch. P5 is judged against those numbers once they are read, and against seed 42 (plain 8.7) until then.
- P1-P4 are otherwise unchanged.
