# Sections 6 and 8: results

These scripts train the plain and residual models and evaluate the planner.
They produce Figure 6, Figure 8, Table 1 (Appendix B), the tables of Appendix C, and the tables of the single-level models and of the residual lower level in the extended appendix.

## Which scripts ran on NYU Torch?

- `launch_l2_arm.sh` launches one top-level arm at one training seed. It calls `scripts/slurm_nyu/l3_train.sbatch` and `scripts/slurm_nyu/eval_with_twin.sbatch`.
- `launch_fixed_resid.sh` calls `launch_l2_arm.sh` for the residual arm at training seeds 42, 43 and 44.
- `launch_kept_packed.sh` resubmits, as packed jobs, the residual arm at the fixed length of two in four environments and at three training seeds.
- `cpu_eval_wp.sbatch`, `cpu_eval.sbatch`, `launch_cpu_eval_wp.sh` and `launch_cpu_eval.sh` evaluate on CPU nodes, with the 50 tasks split into shards. The causal tests of Section 7.1 also use `cpu_eval_wp.sbatch`.
- `pack_train.sbatch`, `train_cpu.sbatch`, `make_twin.sbatch`, `cpu_twin.sbatch`, `pack_eval_tag.sbatch` and `pack_eval.sbatch` are the general training, twin and evaluation jobs of the shared code base.
- `succ_table_dec5.py` prints tasks solved per model and task set.
- `far_tasks_gen.sbatch`, `far_tasks_gen2.sbatch` and `ant_far_tasks.sbatch` write far-goal task sets. Section 6.2 uses FourRoom at three doors and AntMaze at five cells. `reacher_tasks_far.sbatch` writes the Reacher task sets at 50 and 100 steps.
- `ood/` builds and checks the AntMaze task sets at six and nine cells and the FourRoom door levels. `ood/PLAN.md` gives each task set and its step budget.
- `pack_eval_rlb_dec14.sbatch` evaluates the top levels on the residual lower level (extended appendix).
- `remedies/` trains and evaluates the four published remedies that I apply to the plain top level (Section 8). `remedies/README.md` names the module and the switch of each remedy.
- `compute/` holds the compute comparison with ID-WM (extended appendix): `flops.sbatch` runs `flops_pusht_resid.py`, which writes `flops_pusht_resid.json`, and `plot_scatter.py` draws the comparison.

## Which kits ran on NYU Cloud Bursting?

- `bursting/lower/` trains and evaluates the single-level models, ordinary and residual (Section 6.3, with the results by environment in the extended appendix). Its `common.sh` sets the residual lower level.
- `bursting/reacher/` trains and evaluates the Reacher models (Sections 6.1 and 6.3).
- `bursting/hard/` evaluates Reacher at the hard tolerance (extended appendix) and trains two single-level models.
- `bursting/ant/` runs AntMaze with the position term and at far goals, and trains the FourRoom single-level models.
- `bursting/hier/` trains the top levels on the residual lower level (extended appendix). It also holds the single-level models at training seeds 43 and 44. `bursting/hier/jobs/hier_common.sh` holds the far-goal settings and the recipe of the plain arm at training seeds 43 and 44.
- `bursting/antood/` evaluates AntMaze at six and nine cells (Section 6.2 and the extended appendix).
- `bursting/lewam/` runs LeWM with CEM on my tasks (Section 8, Appendix C.2). `bursting/lewam/README_FIRST.txt` explains the kit, and `bursting/lewam/jobs/cem_torch_cpu.sbatch` is its Torch part.

## How are the numbers computed?

- Each run folder holds `metrics.yaml` (`success_rate`) and `eval_config.yaml`.
- `report/scripts/make_figures.py` draws Figure 6 and the figure of the single-level models in the extended appendix. `report/scripts/make_figure_remedies.py` draws Figure 8.
