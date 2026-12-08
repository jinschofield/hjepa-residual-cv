#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 1: one level-2 training on a CPU node (the level trains on cached latents, so it needs no GPU).  ENVDIR, NAME, COMMON, EXTRA.  Resumes from its mid-epoch checkpoint.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0
[ -f $HJEPA_HOME/ckpts/${ENVDIR:?}/${NAME:?}/seed42/DONE ] && { echo "already finished: $NAME"; exit 0; }
/scratch/js16012/envs/hjepa/bin/python train_l3.py --name $NAME --seed 42 ${COMMON:?} ${EXTRA:-} --log_every 2000 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "step|epoch|rror|Trace|saved|mode|denormal"
[ -f $HJEPA_HOME/ckpts/$ENVDIR/$NAME/seed42/DONE ]; rc=$?; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
