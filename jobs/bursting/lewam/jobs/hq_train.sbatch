#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/burst_lewam/logs/%x_%j.out
# Dec 9: HIQL on our training file of E = ant | cube | scene (cache, 500k steps, then our tasks with seeds 42 43 44).
source /scratch/js16012/burst_lewam/jobs/hq_body.sh
