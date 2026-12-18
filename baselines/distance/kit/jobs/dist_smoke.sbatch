#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 11 (distance kit): smoke test of every new path, tiny sizes. Writes $KD/SMOKE_OK only if all steps pass.
source /scratch/js16012/burst_dist/jobs/dist_smoke_body.sh
