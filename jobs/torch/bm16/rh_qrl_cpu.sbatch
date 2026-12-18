#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
# Dec 17: QRL head of one residual-only model on CPU (GPU queue is slow). Same call as t2g/train.sbatch (kind qrl, clip per env, 300,000 steps);
# the 350-minute cap must NOT trigger: a head with fewer than 300,000 steps is moved aside and not used (the GPU job is the fallback).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
source /scratch/js16012/tmp/bypass/t2g/units.sh; urow ${UNIT:?} || exit 9; HP=$(hpath qrl); [ -f $HP ] && { echo "done: $UNIT"; exit 0; }; mkdir -p $(dirname $HP); cd $CODE
[ -f $ZTR ] && [ -f $ZVA ] || { echo "BLOCKED: caches missing"; exit 4; }
$P train_heads.py --kind qrl --cache $ZTR --val_cache $ZVA --out $HP --t2g_clip $TCLIP --max_minutes 350 --device cpu > $(dirname $HP)/train.log 2>&1; r=$?
grep -E "^(HEAD|VAL|SAVED)|time cap|rror|Trace" $(dirname $HP)/train.log | cut -c1-400
if grep -q "time cap" $(dirname $HP)/train.log || ! grep -q "SAVED.* 300000 steps" $(dirname $HP)/train.log; then echo "TRUNCATED or failed: moving the head aside"; [ -f $HP ] && mv $(dirname $HP) $(dirname $HP)_cpu_truncated; exit 1; fi; exit $r
