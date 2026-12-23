# Section 8: published remedies as baselines

These scripts apply four published remedies to the plain top level (training seed 42) and evaluate them.
They produce Figure 8, Table 2 and Table 3 (Appendix C.1) of the report.
I filed the settings before the runs in `docs/baselines_spec_dec22.md`.
The predictions and every later decision are in `docs/baselines_prediction_dec22.md`, each with its time.

## Which code implements each remedy?

| Remedy | Paper | Module | Switch |
|---|---|---|---|
| AWM | Agrawal et al. 2025, arXiv 2512.09929 | `h_jepa/awm.py` | `train_l3.py --awm_z --awm_a --const_lr` |
| ACID | Seo et al. 2026, arXiv 2607.02403 | `h_jepa/acid.py`, `h_jepa/fit_acid_idm.py` | environment variables `ACID_IDM`, `ACID_LAMBDA`, `ACID_LEVEL` |
| GRASP | Psenka et al. 2026, arXiv 2602.00475 | `h_jepa/grasp.py` | environment variables `GRASP=1` and `GRASP_*` |
| Skill-JEPA | Coddou et al. 2026, arXiv 2611.26825 | `h_jepa/skillvae.py` | `train_l3.py --skill_vae_beta` |

Every hook in `train_l3.py`, `models/jepa.py` and `hierarchical_solver.py` is off by default.
AWM and Skill-JEPA change the model, so each has its own model folder (`<plain>_awm`, `<plain>_skill`).
ACID and GRASP change the planner, so each writes into the result folder of the plain model under its own tag (`<env>_l2_seg_acid`, `<env>_l2_seg_k750_grasp`, `<env>_l2_seg_grasp`).

## Which scripts ran on NYU Torch?

- `awm/pack_train_awm.sbatch` fine-tunes the plain top level with AWM, with one process per environment on one GPU. `awm/launch_awm.sh` submits the two training jobs and one evaluation job per environment. `awm/smoke.sbatch` is the CPU test that ran before the GPU jobs.
- `acid/fit.sbatch` fits the inverse model of ACID on real level-2 transitions, with one array task per environment. `acid/eval.sbatch` evaluates the plain model with the ACID cost. `acid/eval_any.sbatch` is the same job for every GPU partition. `acid/smoke.sbatch` is the CPU test.
- `shared/pack_eval_any.sbatch` evaluates a model by its name with the three planner seeds on one GPU. `shared/pack_eval_tag_any.sbatch` evaluates the plain model under a tag, which I use for the check of the plain planner with the final code.
- Each folder has a `NOTES.md`, written by the agent that built the remedy, with the equations, the settings and the known differences from the paper. Each `jobs.txt` lists the job ids.

## How are the numbers collected?

- `report/scripts/baselines_table.py --tex` reads `metrics.yaml` of every cell and writes the rows of Table 2 and of Table 3 and the data file of Figure 8 (`report/data/baselines_dec22.json`).
- For the far goals of Table 3 and of the two far-goal panels of Figure 8, the script reads the result folders `cpu_c3` (FourRoom at three doors) and `ant_l2_seg_d5` (AntMaze at five cells) on NYU Torch. GRASP was not run at far goals.
- The rules for a cell that exists twice (two clusters, two step budgets of GRASP) are in the docstring of that script and in the prediction file.
