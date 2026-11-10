#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=l40s_public,a100_cds,h200_cds,h200_public
#SBATCH --gres=gpu:1
#SBATCH --job-name=droid_cache
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Frozen DROID level 1 over whole episodes, one shard.  SPLIT=train|val  N=<episodes>  SHARD=<i>  NSHARDS=<k>  [EXTRA]
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0
/scratch/js16012/envs/hjepa/bin/python droid_cache.py --split ${SPLIT:-train} --n ${N:-0} --shard ${SHARD:-0} --nshards ${NSHARDS:-1} --offset ${OFFSET:-0} ${EXTRA:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat"
rc=${PIPESTATUS[0]}; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
