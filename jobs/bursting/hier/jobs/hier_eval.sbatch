#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 9: the three planner seeds (42 43 44) of one rlb arm on one hierarchical evaluation, as three processes on ONE GPU.
# BASE=1: a plain-lower-level baseline twin instead. E, TS (training seed, default 42), ARM (l2o_fixed2 | l2o_fact_fixed2_resid | l2o_rand_uni | l2o_fact_uni_resid), EVI (evaluation index in hrow's EVALS, 1-based).
source /scratch/js16012/burst_hier/jobs/hier_eval_body.sh
