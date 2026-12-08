#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Evaluation that makes its own held-length twin if missing (no separate twin job, no dependency hop).
#   TWIN_SRC=<arm name> HELD=<d|free> ENV=<env dir> [CKPT_SEED] POLICY=<twin ckpt path> EVALCFG OUTDIR SEED [EVAL_SCRIPT=hjepa_eval|droid_eval]
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/tmp PYTHONUNBUFFERED=1
if [ ! -f "${POLICY:?}" ]; then
  R=/scratch/js16012/H-JEPA_official; lock=/scratch/js16012/tmp/locks/twin_${TWIN_SRC:?}_fd${HELD:?}.lock; mkdir -p /scratch/js16012/tmp/locks
  ( flock -w 1800 9; [ -f "$POLICY" ] || CUDA_VISIBLE_DEVICES= CKPT_SEED=${CKPT_SEED:-42} HJEPA_CKPT_ENV=${ENV:-ant} /scratch/js16012/envs/hjepa/bin/python $R/h_jepa/make_forced_dur.py $TWIN_SRC ${TWIN_SRC}_fd$HELD $HELD ) 9>$lock
  [ -f "$POLICY" ] || { echo "twin $POLICY still missing"; exit 2; }
fi
exec bash /scratch/js16012/H-JEPA_official/scripts/slurm_nyu/${EVAL_SCRIPT:-hjepa_eval}.sbatch
