# Section 7: why the residual predictor helps

These scripts test the account of Section 7 at planning time. No test re-trains a model.
They ran on NYU Torch.

| Result | Scripts |
|---|---|
| Causal tests: block, add and erase (Section 7.1, Figure 7) | `manpool.sbatch` runs `h_jepa/dump_manpool.py`, which writes the pool of real states. `launch_erase_envs.sh` launches the erase runs through `../06_results/cpu_eval_wp.sbatch`. The table is `zsnap_table_dec6.py`, and the filed prediction is `zsnap_prediction_dec6.md`. `erase_ant_table.py` tabulates the AntMaze erase runs. |
| CEM at the top level (Section 7.2, with the values by training seed in the extended appendix) | `cem2_feeder.sh` submits `cpu_eval_cem.sbatch`, which runs `cem_eval_wrap.py`. The table is `cem2_table.py`, and its output of 18 Dec is `report/data/cem2_table_dec18.txt`. The prediction filed on 8 Dec is `cem_resid_prediction_dec8.md`. |
| Transplant test (Section 7.2, with the table in the extended appendix) | `transplant_dec9.py`, run by `transplant_dec9.sbatch`. The table is `transplant_table_dec9.py`, with output `transplant_table_dec9_out.txt`. The rule is `transplant_prediction_dec9.md`. |
| Properties against success (Section 7, with the figure in the extended appendix) | `fws_corr_dec9.py`, run by `fwdshare_corr.sbatch` over the model lists in `fws_arms/`. The output is copied to `report/data/fws_corr_dec9.json`. The expectation filed before the run is `fwdshare_corr_expect_dec9.md`. |

The block, add and carry runs use `../06_results/cpu_eval_wp.sbatch` with another `ZSNAP_MODE`. Their launch lines are not in a file.

## Earlier tests

- Bound on the latent actions of plain (long Agent Log, `report/agent_log_full.tex`): `launch_clip.sh` and `clip_table.py`. The numbers in the report trace only to the deck notes in `causal1_notes.txt` (see `report/CLAIM_AUDIT.md`).
- Search test and penalty test (the penalty test is in the long Agent Log): `gradflow.sbatch` and `gradflow2.sbatch` run `h_jepa/diag_gradflow.py` and `h_jepa/diag_gradflow2.py`. The tables are `gradflow*_table_dec6.py`, and the filed prediction is `gradflow_prediction_dec6.md`. `man_table_dec6.py` tabulates the runs with the penalty on off-data states.
- Snapping test (each chosen latent action replaced by its nearest real one): `snap_prediction_dec6.md`. The report does not cite it.
