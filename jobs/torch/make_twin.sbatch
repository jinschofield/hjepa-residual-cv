#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 6: forced-length evaluation twin of a trained top level (ENVN, FULL; length 2).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/H-JEPA_official/h_jepa
HJEPA_CKPT_ENV=${ENVN:?} CKPT_SEED=42 /scratch/js16012/envs/hjepa/bin/python make_forced_dur.py ${FULL:?} ${FULL}_fd2 2 2>&1 | grep -v -i warn | tail -3
ls $HJEPA_HOME/ckpts/$ENVN/${FULL}_fd2/seed42/${FULL}_fd2_object.ckpt
