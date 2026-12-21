#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/burst_lewam/logs/%x_%j.out
# Dec 9: trains LeWAM on our training file of environment E (their recipe, SPE batches per epoch), then evaluates it on our tasks with planner seeds 42 43 44.
# E = pusht | fourroom | cube | reacher | scene | ant. Optional: SPE, EVAL=0, SEEDS. Results: $H/results/lewam_<E>/<eval config>/p<seed>.
export TRAIN=1
source /scratch/js16012/burst_lewam/jobs/lw_body.sh
