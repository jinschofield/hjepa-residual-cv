#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 9 (wave 1): lower level at seed TS (43 | 44), VAR = resid (<E>_lewm_resid) or ord (<E>_lewm), recipe of the same model at seed 42,
# then its flat-planner evaluation (3 planner seeds packed). One seed per GPU: pixel training is GPU-bound and its
# memory on the 40 GB A100 at the seed-42 batch is not measured, so two seeds are not packed. E = fourroom | ant | pusht | cube.
source /scratch/js16012/burst_hier/jobs/hier_lower_body.sh
