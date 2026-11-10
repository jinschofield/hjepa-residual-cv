#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --job-name=l3_train
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Third level on the frozen pretrained base from the level-2 cache.  NAME=<run name>  ARGS="<train_l3.py arguments after --name>"
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
DONE=$HJEPA_HOME/ckpts/${ENVDIR:-ant}/${NAME:?}/seed${SEED:-42}/DONE   # ENVDIR: ant (default) or pusht; pass --out_root in ARGS to match
if [ -f "$DONE" ]; then echo "already finished: $(cat $DONE)"; exit 0; fi
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0
/scratch/js16012/envs/hjepa/bin/python train_l3.py --name $NAME --seed ${SEED:-42} ${ARGS:?} 2>&1 | grep --line-buffered -v -i "warn\|deprecat"
rc=${PIPESTATUS[0]}; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
