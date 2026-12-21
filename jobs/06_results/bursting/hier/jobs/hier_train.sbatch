#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 9 (wave 2b): level 2 on the frozen residual lower level <E>_lewm_resid, one arm at training seeds 42 43 44 as parallel processes on ONE GPU,
# then the held-length-2 twins and the hash check of level 1. E = fourroom | ant | pusht | cube; ARMS_RUN (one arm), SEEDS ("42 43 44"): 3 processes.
source /scratch/js16012/burst_hier/jobs/hier_train_body.sh
