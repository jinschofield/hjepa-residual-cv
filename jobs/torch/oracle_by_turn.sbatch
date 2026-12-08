#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
CUDA_VISIBLE_DEVICES= /scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/oracle_by_turn.py 2>&1 | grep -v -i warn
