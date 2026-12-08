#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 1: a statistics-only copy of the Push-T training file (every column except the pixels), so that an evaluation can run where the 46 GB file is not.
K=/scratch/js16012/burst_kit; mkdir -p $K/data
[ -f $K/data/pusht_expert_train.h5 ] || /scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/kit_prep.py /scratch/js16012/hjepa_home/pusht_expert_train.h5 $K/data/pusht_expert_train.h5 2>&1 | grep -v -i warn
ls -la $K/data/*.h5
