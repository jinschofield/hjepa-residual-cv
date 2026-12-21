#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
/scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/peek_traj.py 2>&1 | grep -v -i warn | cut -c1-900
