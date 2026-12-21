#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 8: trains one single-level lower level (ordinary or residual), then evaluates it alone. E = ant | fourroom | cube | scene | reacher; VAR = ord | resid.
# Optional: EPOCHS (default per environment), BATCH (default 64), EVAL=0 (no evaluation in this job), OVERRIDES. Account: sbatch -A.
export TRAIN=1
source /scratch/js16012/burst_lower/jobs/lower_body.sh
