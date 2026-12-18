#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 11 (distance kit): EUNITS (env:seed:kind:evi list) run one after another; each = planner seeds 42 43 44 packed on one GPU. --time set by the chain.
source /scratch/js16012/burst_dist/jobs/dist_eval_body.sh
