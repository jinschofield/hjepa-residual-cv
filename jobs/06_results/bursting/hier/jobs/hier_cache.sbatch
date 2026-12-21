#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 9 (wave 2a): level-1 caches of the residual lower level at seeds 42 43 44 of one environment, three processes on ONE GPU. E, optional SEEDS.
source /scratch/js16012/burst_hier/jobs/hier_cache_body.sh
