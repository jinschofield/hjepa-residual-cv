#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/js16012/tmp/bypass/hijack/%x_%j.out
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
/scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/hijack/hijack_analyze.py ${OUT:-/scratch/js16012/hjepa_talks/cv_thu/hijack} ${TAG:-}
