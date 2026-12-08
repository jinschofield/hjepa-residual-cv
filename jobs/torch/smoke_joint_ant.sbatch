#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
/scratch/js16012/tmp/bypass/smoke_joint_ant.sh 2>&1 | tee /scratch/js16012/tmp/bypass/smoke_joint_ant.log
grep -q "^BYPASS" /scratch/js16012/tmp/bypass/smoke_joint_ant.log && grep -q "^INFO" /scratch/js16012/tmp/bypass/smoke_joint_ant.log
