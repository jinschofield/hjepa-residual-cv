#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --job-name=pusht_stats
#SBATCH --output=/scratch/js16012/hjepa_talks/cv_thu/compute/stats_%j.out
export CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/hjepa_talks/cv_thu/compute/src && /scratch/js16012/envs/hjepa/bin/python task_stats.py
