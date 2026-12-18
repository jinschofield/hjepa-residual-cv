# Distance-baselines kit (Dec 11): CRL / QRL / HILP goal distances on the frozen plain H-JEPA, Cloud Bursting, DL account

Status: prepared, NOT submitted (user approved the scope; submission is the user's paste). Nothing in this kit has run. The Torch `H-JEPA_official` is unchanged.

- Design, paper quotes and every adaptation: `DESIGN.md`.
- Pre-registration: `/scratch/js16012/tmp/bypass/distbase_prediction_dec11.md` (Torch).
- Steps for the user: `PASTE.txt`.

## Files

- `burst_dist.tar.gz` holds the code and jobs. It unpacks to `/scratch/js16012/burst_dist`.
- `burst_dist_data.tar` holds the plain models (objects, fd2 twins, normalizers) and the small level-1 caches. It unpacks to
  `burst_dist/data/H/...`. `dist_install.sh` copies a file into `$H` only where none exists, then md5-checks every input against Torch.
- The data bundle also holds the AntMaze seed-43/44 plain models and twins. The 3 GB AntMaze `l1_train.pt` is in neither bundle. Block 2b copies it only if the check says MISSING.

## Jobs (all `ds_ga_1008_002-2026fa`, `c12m85-a100-1`, one A100 each; GPU-h = A100 estimate)

Scope approved by the user (Dec 11):
- AntMaze at training seeds 42, 43 and 44; FourRoom at seed 42.
- Normal and far blocks.
- That gives 4 training units x 3 heads = 12 heads, and 12 evaluation units per block. One evaluation unit = one head with planner seeds
  42 43 44 packed on one GPU.

| block | jobs | what | time limit | GPU-h estimate |
|---|---|---|---|---|
| smoke | 1 | unit tests; tiny caches and heads for all 4 training units packed; 3 FourRoom units run one after another in one job (2 tasks); AntMaze s43 qrl; FourRoom far hilp | 2.5 h | ~1 |
| train | 1 | caches for 4 units, then all 12 heads at once on one GPU (each 3e5 steps or 420 min) | 10 h | ~4-8 |
| eval, normal | 5 | 12 units packed first-fit by estimate (AntMaze 3.5 h, FourRoom 2.5 h per unit), at most 10 h of units per job | 4.7-11.9 h | ~39 |
| far | 6 | 12 units, the same packing (AntMaze 5 h, FourRoom 3.5 h per unit) | 8.9-12 h | ~55.5 |
| **total** | **13** | | | **~100-104** |

- Evaluation jobs wait (afterok) on the training job.
- A unit that does not finish inside its job is resubmitted by re-running the chain line; finished planner seeds are skipped.
- The estimates come from the grid kit's Torch times, already with x1.3 margin and x1.6 for packing three. They are not measured on
  Bursting; the smoke log prints the iterations per second of each head.
- The four AntMaze far units estimated at 10 h each have a 12 h limit. If one times out, re-run the line.

## Gates and checks inside the jobs

- **Smoke gate.** `train`, `eval` and `far` refuse until `$KD/SMOKE_OK` exists (`NOSMOKE=1` overrides).
- **Patch check.** Every evaluation stops at once if the hook is not in `hierarchical_solver.py`.
- **md5 check.** Every job checks its inputs against Torch's md5 and stops on MISSING or DIFFERENT.
- **Encoder check.** Every evaluation checks that the head was trained on the twin's own level-2 encoder (hash).
- **Caps.** The chain submits at most `MAXSUB=20` jobs per run. It skips finished and queued work, and evaluations wait (afterok) on their
  environment's training job.

## Outputs

- Heads: `$H/distheads/<env>/s<seed>/<kind>/head.pt` with `.json` (validation flatness and Spearman, parameters, FLOPs, train seconds) and `train.log`.
- Results: `$H/results/<twin>/<tag>_dc_<kind>/p42..44`, where tag = `ant_l2_seg`, `fourroom_l2_seg`, `ant_l2_seg_d5` or `far_c3`.
  Each has a `ledger.json`.
- Status: `bash /scratch/js16012/burst_dist/jobs/dist_status.sh`.

## Open points

- AntMaze `l1_train.pt` may not be on Bursting (3 GB). Block 2b copies it if it is missing.
- FourRoom far: Torch's baseline tag is `cpu_c3` (CPU). Bursting runs `far_c3`, with the same overrides on GPU, as in the hier kit.
- The heads add their term; they do not replace the latent score. This mirrors POSCOST. `DISTCOST_ONLY=1` exists but is not planned.
