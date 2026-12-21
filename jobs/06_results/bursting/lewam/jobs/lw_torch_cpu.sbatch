#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=lwcpu
#SBATCH --output=/scratch/js16012/burst_lewam/logs/%x_%j.out
# Dec 9, TORCH CPU: evaluation only (lw_body.sh with TRAIN=0) of a LeWAM or GCBC checkpoint on our tasks, 3 planner seeds
# in parallel (4 threads each). For the released Push-T checkpoint (about 2.2 s per replan on CPU, so about 35 min per seed):
#   sbatch --export=ALL,E=pusht /scratch/js16012/burst_lewam/jobs/lw_torch_cpu.sbatch
# Results: $H/results/lewam_pusht/pusht_flat/p<seed>. Finished seeds are skipped; a seed resumes at its first unfinished task.
export CUDA_VISIBLE_DEVICES= HJEPA_DEVICE=cpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TRAIN=0
export GL_SHIMS=/scratch/js16012/tmp LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
source /scratch/js16012/burst_lewam/jobs/lw_body.sh
