#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --job-name=cemcpu
#SBATCH --output=/scratch/js16012/burst_lewam/logs/%x_%j.out
# Dec 9, TORCH CPU: LeWM's CEM planner on one single-level model (MODELS=<name>) of environment E, 3 planner seeds in
# parallel (4 threads each). Same body as the Bursting GPU job. Use for Push-T (its models live on Torch; no renderer needed):
#   sbatch --export=ALL,E=pusht,MODELS=pusht_lewm       /scratch/js16012/burst_lewam/jobs/cem_torch_cpu.sbatch
#   sbatch --export=ALL,E=pusht,MODELS=pusht_lewm_resid /scratch/js16012/burst_lewam/jobs/cem_torch_cpu.sbatch
# Finished seeds are skipped; an interrupted seed resumes at its first unfinished task.
export CUDA_VISIBLE_DEVICES= HJEPA_DEVICE=cpu DEV=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export GL_SHIMS=/scratch/js16012/tmp LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
source /scratch/js16012/burst_lewam/jobs/cem_body.sh
