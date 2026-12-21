#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home; H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official
for F in ${FULLS:?}; do T=${F}_fd2; P=$H/ckpts/${ENV:?}/$T/seed42/${T}_object.ckpt; [ -f $P ] || CUDA_VISIBLE_DEVICES= CKPT_SEED=42 HJEPA_CKPT_ENV=$ENV /scratch/js16012/envs/hjepa/bin/python $R/h_jepa/make_forced_dur.py $F $T 2 2>&1 | tail -2; ls -la $P | cut -c1-200; done
