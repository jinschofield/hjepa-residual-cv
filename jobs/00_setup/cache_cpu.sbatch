#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 5: level-1 latent caches of a base model on a CPU node.  CK (checkpoint), CFG (train config), PREFIX (cache name prefix).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0; rc=0
for sp in val train; do o=$HJEPA_HOME/l3cache/${PREFIX:?}_l1_$sp.pt; [ -f $o ] && continue
  /scratch/js16012/envs/hjepa/bin/python l3_cache.py --split $sp --pretrained ${CK:?} --config ${CFG:?} --level 1 --out $o.tmp 2>&1 | grep -v -i warn | tail -4; [ -f $o.tmp ] && mv $o.tmp $o || rc=1; echo "$sp elapsed=${SECONDS}s"; done
ls -la $HJEPA_HOME/l3cache/${PREFIX}_l1_*.pt; echo "rc=$rc"; exit $rc
