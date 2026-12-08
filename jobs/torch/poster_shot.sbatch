#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=poster_shot
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export TMPDIR=/scratch/js16012/tmp PUPPETEER_CACHE_DIR=/scratch/js16012/puppeteer HOME=/scratch/js16012/tmp/fakehome; mkdir -p $HOME
cd /scratch/js16012/npm && cp /scratch/js16012/hjepa_poster/shot.js ./shot_poster.js && node shot_poster.js 2>&1 | tail -8
