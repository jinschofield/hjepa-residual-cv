#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
cd /scratch/js16012/baselines/distance_t2g && CUDA_VISIBLE_DEVICES= /scratch/js16012/envs/hjepa/bin/python tests/test_heads.py 2>&1 | grep -v "^distance" | tail -16
