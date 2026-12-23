# Extended appendix: dynamics realism under a learned objective

These scripts test whether the residual predictor still helps once the planner's cost is a learned goal distance (QRL, T2G).
They produce the appendix on learned distances of the extended report (`report/report_full.pdf`).
They ran on NYU Torch.

| Result | Scripts |
|---|---|
| Exploitation gap (extended appendix) | `exploit_gap/`: `gpu_eval.sbatch` runs the logged evaluation (`common.sh` sets `HJEPA_WPLOG_ALL=1`), `head_cpu.sbatch` trains the QRL head of the FourRoom residual model, and `exploit_gap.py` scores the log. The result is `exploit_gap/result.json`, and the filed prediction is `exploit_gap_prediction_dec15.md`. |
| QRL on plain, and QRL heads on reduced data (extended appendix) | `pack_eval_dc_dec13.sbatch` evaluates with a learned distance. `t2g/` trains and evaluates the T2G and QRL heads: `train.sbatch`, `cov_train.sbatch` (reduced data), `eval.sbatch`, `submit.sh`, `submit_cov.sh` and `table.py`. The cells come from `report/scripts/coverage_cells.py`. The filed predictions are `distbase_prediction_dec11.md` and `t2g_both_prediction_dec13.md`. |
| Residual-only model with a learned distance (extended appendix) | `bm16/`: `rh_worker.sbatch`, `rh_cpu.sbatch` and `rh_qrl_cpu.sbatch` run the units in `rh_units.txt`. `rh_table.py` writes `resid_heads.md`, and `paired.py` computes the paired bootstrap over tasks. The filed prediction is `resid_heads_prediction_dec17.md`. |

The heads themselves are in `baselines/distance/` and `baselines/distance_t2g/`.
