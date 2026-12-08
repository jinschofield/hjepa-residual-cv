#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
MOVES=1 /scratch/js16012/envs/hjepa/bin/python -W ignore /scratch/js16012/tmp/bypass/q2parts_table.py
