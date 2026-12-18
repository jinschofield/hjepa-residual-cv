#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/burst_lewam/logs/%x_%j.out
# Dec 9: LeWM's own CEM planner on our single-level models of environment E (ordinary and residual), 3 planner seeds, one GPU.
# Finished seeds are skipped, and each seed resumes per task chunk after a requeue.
source /scratch/js16012/burst_lewam/jobs/cem_body.sh
