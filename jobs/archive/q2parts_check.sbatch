#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
python3 /scratch/js16012/tmp/bypass/q2parts_check.py /scratch/js16012/H-JEPA_official/logs/q2parts_smoke_${SMOKE:?}.out
