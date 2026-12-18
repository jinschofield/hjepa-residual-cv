Paired residual - plain, by task (seed-42 twins, one CPU process per task). Tasks in both runs: 50. Plain solved 21, residual solved 25.

### all tasks (n = 50)
| measure | plain mean | residual mean | diff (res - plain) | 95% CI | residual better / worse / tie |
|---|---|---|---|---|---|
| 1. plan tracks reality (median ratio) | 0.531 | 0.562 | +0.031 | [-0.083, +0.140] | 30 / 20 / 0 (n=50) |
| 2. replans flipping direction (share) | 0.229 | 0.159 | -0.069 | [-0.112, -0.025] | 35 / 15 / 0 (n=50) |
| 3a. promised/achieved (task sum ratio; tasks with >0.5 m total real progress) | 2.268 | 2.163 | -0.10 | [-1.07, +0.75] | 13 / 21 / 0 (n=34) |
| 3b. promised - achieved per plan (m) | 0.119 | 0.147 | +0.028 | [-0.027, +0.081] | 20 / 30 / 0 (n=50) |
| 4. median nn ratio of planned z | 25.442 | 33.893 | +8.45 | [+5.62, +11.39] | 11 / 39 / 0 (n=50) |
| 5. path efficiency | 0.220 | 0.236 | +0.016 | [-0.047, +0.081] | 25 / 25 / 0 (n=50) |

### both fail (n = 18)
| measure | plain mean | residual mean | diff (res - plain) | 95% CI | residual better / worse / tie |
|---|---|---|---|---|---|
| 1. plan tracks reality (median ratio) | 0.488 | 0.485 | -0.004 | [-0.258, +0.245] | 10 / 8 / 0 (n=18) |
| 2. replans flipping direction (share) | 0.319 | 0.230 | -0.089 | [-0.178, +0.004] | 14 / 4 / 0 (n=18) |
| 3a. promised/achieved (task sum ratio; tasks with >0.5 m total real progress) | 1.740 | 3.503 | +1.76 | [+0.23, +3.55] | 1 / 5 / 0 (n=6) |
| 3b. promised - achieved per plan (m) | 0.085 | 0.081 | -0.004 | [-0.075, +0.071] | 8 / 10 / 0 (n=18) |
| 4. median nn ratio of planned z | 28.929 | 44.504 | +15.58 | [+11.68, +19.34] | 1 / 17 / 0 (n=18) |
| 5. path efficiency | 0.013 | 0.009 | -0.004 | [-0.055, +0.047] | 9 / 9 / 0 (n=18) |

### both solve (n = 14)
| measure | plain mean | residual mean | diff (res - plain) | 95% CI | residual better / worse / tie |
|---|---|---|---|---|---|
| 1. plan tracks reality (median ratio) | 0.580 | 0.668 | +0.088 | [-0.016, +0.193] | 10 / 4 / 0 (n=14) |
| 2. replans flipping direction (share) | 0.134 | 0.122 | -0.012 | [-0.073, +0.049] | 7 / 7 / 0 (n=14) |
| 3a. promised/achieved (task sum ratio; tasks with >0.5 m total real progress) | 1.602 | 1.650 | +0.05 | [-0.22, +0.28] | 7 / 7 / 0 (n=14) |
| 3b. promised - achieved per plan (m) | 0.161 | 0.170 | +0.009 | [-0.070, +0.075] | 6 / 8 / 0 (n=14) |
| 4. median nn ratio of planned z | 21.156 | 23.208 | +2.05 | [-0.02, +4.06] | 4 / 10 / 0 (n=14) |
| 5. path efficiency | 0.470 | 0.425 | -0.046 | [-0.099, +0.003] | 5 / 9 / 0 (n=14) |
