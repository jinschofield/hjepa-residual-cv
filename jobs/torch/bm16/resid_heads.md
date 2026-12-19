# Residual-only model with learned distances (Dec 17-18 2026)

Pre-registration: /scratch/js16012/tmp/bypass/resid_heads_prediction_dec17.md. Training seed 42, 50 tasks, success %, mean (planner 42/43/44). QRL is added to the model cost (weight 1, power 2); T2G replaces it (power 1). Paired bootstrap over tasks (10,000 resamples): difference in points with a 95% interval; * = interval excludes 0. T = /scratch/js16012/hjepa_home/results/, B = /scratch/js16012/burst_results/.

## Cube

| row | mean (planner 42/43/44) | path |
|---|---|---|
| residual, no head | 53.3 (52/48/60) | `T/cube_l2o_fact_fixed2_resid_fd2/cube_l2_seg` |
| residual + QRL | 52.0 (56/48/52) | `T/cube_l2o_fact_fixed2_resid_fd2/cube_l2_seg_dc_qrl` |
| residual + T2G | 52.0 (50/48/58) | `T/cube_l2o_fact_fixed2_resid_fd2/cube_l2_seg_dc_t2g` |
| plain, no head | 44.7 (40/48/46) | `T/cube_l2o_fixed2_fd2/cube_l2_seg` |
| plain + QRL | 48.0 (38/50/56) | `T/cube_l2o_fixed2_fd2/cube_l2_seg_dc_qrl` |
| plain + T2G | 44.7 (40/52/42) | `T/cube_l2o_fixed2_fd2/cube_l2_seg_dc_t2g` |
| both, no head | 64.0 (62/58/72) | `T/cube_l2o_fact_uni_resid_fd2/cube_l2_seg` |
| both + QRL | 59.3 (58/64/56) | `T/cube_l2o_fact_uni_resid_fd2/cube_l2_seg_dc_qrl` |
| both + T2G | 60.7 (56/62/64) | `T/cube_l2o_fact_uni_resid_fd2/cube_l2_seg_dc_t2g` |

| paired comparison | difference |
|---|---|
| E1: (residual + QRL) - (plain + QRL) | +4.0 [-6.7, +14.7] |
| E2: (residual + QRL) - (residual, no head) | -1.3 [-13.3, +10.0] |
| (both + QRL) - (residual + QRL) | +7.3 [-3.3, +18.7] |
| E1: (residual + T2G) - (plain + T2G) | +7.3 [-4.0, +18.7] |
| E2: (residual + T2G) - (residual, no head) | -1.3 [-12.0, +9.3] |
| (both + T2G) - (residual + T2G) | +8.7 [-2.0, +19.3] |

## FourRoom far (3 doors)

| row | mean (planner 42/43/44) | path |
|---|---|---|
| residual, no head | 24.0 (22/28/22) | `T/fourroom_l2o_fact_fixed2_resid_fd2/cpu_c3` |
| residual + QRL | 18.0 (16/16/22) | `T/fourroom_l2o_fact_fixed2_resid_fd2/far_c3_dc_qrl` |
| residual + T2G | 93.3 (94/98/88) | `T/fourroom_l2o_fact_fixed2_resid_fd2/far_c3_dc_t2g` |
| plain, no head | 1.3 (2/2/0) | `T/fourroom_l2o_fixed2_fd2/cpu_c3` |
| plain + QRL | 45.3 (48/42/46) | `B/fourroom_l2o_fixed2_fd2/far_c3_dc_qrl` |
| plain + T2G | 39.3 (40/40/38) | `T/fourroom_l2o_fixed2_fd2/far_c3_dc_t2g` |
| both, no head | 68.0 (74/60/70) | `T/fourroom_l2o_fact_uni_resid_fd2/cpu_c3` |
| both + QRL | 62.7 (58/58/72) | `T/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_qrl` |
| both + T2G | 99.3 (100/100/98) | `T/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_t2g` |

| paired comparison | difference |
|---|---|
| E1: (residual + QRL) - (plain + QRL) | -27.3 [-41.3, -12.7] * |
| E2: (residual + QRL) - (residual, no head) | -6.0 [-20.0, +7.3] |
| (both + QRL) - (residual + QRL) | +44.7 [+31.3, +57.3] * |
| E1: (residual + T2G) - (plain + T2G) | +54.0 [+39.3, +68.0] * |
| E2: (residual + T2G) - (residual, no head) | +69.3 [+58.7, +79.3] * |
| (both + T2G) - (residual + T2G) | +6.0 [+2.0, +11.3] * |

## AntMaze normal

| row | mean (planner 42/43/44) | path |
|---|---|---|
| residual, no head | 51.3 (46/52/56) | `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg` |
| residual + QRL | 83.3 (86/80/84) | `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_dc_qrl_f100` |
| residual + T2G | 79.3 (76/86/76) | `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_dc_t2g` |
| plain, no head | 42.0 (50/38/38) | `T/l2o_fixed2_fd2/ant_l2_seg` |
| plain + QRL | 82.7 (82/82/84) | `B/l2o_fixed2_fd2/ant_l2_seg_dc_qrl` |
| plain + T2G | 78.0 (68/86/80) | `T/l2o_fixed2_fd2/ant_l2_seg_dc_t2g` |
| both, no head | 72.7 (80/66/72) | `T/l2o_fact_uni_resid_fd2/ant_l2_seg` |
| both + QRL | 77.3 (76/84/72) | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_dc_qrl` |
| both + T2G | 68.7 (64/68/74) | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_dc_t2g` |

| paired comparison | difference |
|---|---|
| E1: (residual + QRL) - (plain + QRL) | +0.7 [-6.7, +8.7] |
| E2: (residual + QRL) - (residual, no head) | +32.0 [+21.3, +43.3] * |
| (both + QRL) - (residual + QRL) | -6.0 [-14.0, +2.0] |
| E1: (residual + T2G) - (plain + T2G) | +1.3 [-7.3, +10.0] |
| E2: (residual + T2G) - (residual, no head) | +28.0 [+15.3, +40.7] * |
| (both + T2G) - (residual + T2G) | -10.7 [-20.7, -1.3] * |

## AntMaze far 5 cells

| row | mean (planner 42/43/44) | path |
|---|---|---|
| residual, no head | 5.3 (6/4/6) | `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_d5` |
| residual + QRL | 64.0 (54/64/74) | `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_d5_dc_qrl_f100` |
| residual + T2G | 65.3 (72/64/60) | `T/l2o_fact_fixed2_resid_fd2/ant_l2_seg_d5_dc_t2g` |
| plain, no head | 8.7 (8/10/8) | `T/l2o_fixed2_fd2/ant_l2_seg_d5` |
| plain + QRL | 68.7 (66/72/68) | `B/l2o_fixed2_fd2/ant_l2_seg_d5_dc_qrl` |
| plain + T2G | 68.7 (70/60/76) | `T/l2o_fixed2_fd2/ant_l2_seg_d5_dc_t2g` |
| both, no head | 28.7 (32/30/24) | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d5` |
| both + QRL | 56.7 (52/52/66) | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d5_dc_qrl` |
| both + T2G | 59.3 (60/62/56) | `T/l2o_fact_uni_resid_fd2/ant_l2_seg_d5_dc_t2g` |

| paired comparison | difference |
|---|---|
| E1: (residual + QRL) - (plain + QRL) | -4.7 [-15.3, +6.7] |
| E2: (residual + QRL) - (residual, no head) | +58.7 [+50.7, +66.7] * |
| (both + QRL) - (residual + QRL) | -7.3 [-16.7, +2.0] |
| E1: (residual + T2G) - (plain + T2G) | -3.3 [-16.0, +9.3] |
| E2: (residual + T2G) - (residual, no head) | +60.0 [+52.0, +68.0] * |
| (both + T2G) - (residual + T2G) | -6.0 [-15.3, +3.3] |

## Push-T

| row | mean (planner 42/43/44) | path |
|---|---|---|
| residual, no head | 45.3 (44/40/52) | `T/pusht_l2o_fact_fixed2_resid_fd2/pusht_l2_seg` |
| residual + QRL | 41.3 (36/44/44) | `T/pusht_l2o_fact_fixed2_resid_fd2/pusht_l2_seg_dc_qrl` |
| residual + T2G | 45.3 (40/42/54) | `T/pusht_l2o_fact_fixed2_resid_fd2/pusht_l2_seg_dc_t2g` |
| plain, no head | 37.3 (44/32/36) | `T/pusht_l2o_fixed2_fd2/pusht_l2_seg` |
| plain + QRL | 48.0 (48/44/52) | `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_qrl` |
| plain + T2G | 48.7 (46/54/46) | `T/pusht_l2o_fixed2_fd2/pusht_l2_seg_dc_t2g` |
| both, no head | 43.3 (44/42/44) | `T/pusht_l2o_fact_uni_resid_fd2/pusht_l2_seg` |
| both + QRL | 36.0 (38/38/32) | `T/pusht_l2o_fact_uni_resid_fd2/pusht_l2_seg_dc_qrl` |
| both + T2G | 39.3 (50/32/36) | `T/pusht_l2o_fact_uni_resid_fd2/pusht_l2_seg_dc_t2g` |

| paired comparison | difference |
|---|---|
| E1: (residual + QRL) - (plain + QRL) | -6.7 [-16.0, +2.7] |
| E2: (residual + QRL) - (residual, no head) | -4.0 [-13.3, +6.0] |
| (both + QRL) - (residual + QRL) | -5.3 [-16.0, +5.3] |
| E1: (residual + T2G) - (plain + T2G) | -3.3 [-14.7, +7.3] |
| E2: (residual + T2G) - (residual, no head) | +0.0 [-8.7, +8.7] |
| (both + T2G) - (residual + T2G) | -6.0 [-15.3, +3.3] |

## FourRoom normal

| row | mean (planner 42/43/44) | path |
|---|---|---|
| residual, no head | 98.7 (98/98/100) | `T/fourroom_l2o_fact_fixed2_resid_fd2/fourroom_l2_seg` |
| residual + QRL | 100.0 (100/100/100) | `T/fourroom_l2o_fact_fixed2_resid_fd2/fourroom_l2_seg_dc_qrl` |
| residual + T2G | not finished | `T/fourroom_l2o_fact_fixed2_resid_fd2/fourroom_l2_seg_dc_t2g` |
| plain, no head | 67.3 (64/68/70) | `T/fourroom_l2o_fixed2_fd2/fourroom_l2_seg` |
| plain + QRL | 100.0 (100/100/100) | `B/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_qrl` |
| plain + T2G | 100.0 (100/100/100) | `T/fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_t2g` |
| both, no head | 100.0 (100/100/100) | `T/fourroom_l2o_fact_uni_resid_fd2/fourroom_l2_seg` |
| both + QRL | 100.0 (100/100/100) | `T/fourroom_l2o_fact_uni_resid_fd2/fourroom_l2_seg_dc_qrl` |
| both + T2G | 100.0 (100/100/100) | `T/fourroom_l2o_fact_uni_resid_fd2/fourroom_l2_seg_dc_t2g` |

| paired comparison | difference |
|---|---|
| E1: (residual + QRL) - (plain + QRL) | +0.0 [+0.0, +0.0] |
| E2: (residual + QRL) - (residual, no head) | +1.3 [+0.0, +4.0] |
| (both + QRL) - (residual + QRL) | +0.0 [+0.0, +0.0] |
| E1: (residual + T2G) - (plain + T2G) | not finished |
| E2: (residual + T2G) - (residual, no head) | not finished |
| (both + T2G) - (residual + T2G) | not finished |

