#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 13 phase 2 (QRL data coverage): unit tests; caches of CUNITS models not yet cached; QRL heads on fixed episode subsets, all packed on
# ONE GPU. HEADS = "model:pct ..." (pct 100/25/10); subset seed EP_SEED (default 0). Head dir distheads_t2g/<model>/qrl_f<pct> (100 -> qrl_f100).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
source /scratch/js16012/tmp/bypass/t2g/units.sh
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) if [ -z "$RESUB" ]; then echo "bad node $(hostname -s): resubmitting once"; sbatch --export=ALL,RESUB=1 --job-name=${SLURM_JOB_NAME} "$0"; fi; exit 99;; esac
cd $CODE; SECONDS=0; ES=${EP_SEED:-0}
echo "cov train | heads [${HEADS:?}] | ep_seed $ES | node $(hostname -s)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CUDA_VISIBLE_DEVICES= $P tests/test_heads.py 2>&1 | tail -3; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "BLOCKED: unit tests failed"; exit 6; }
for u in $(for h in $HEADS; do echo ${h%%:*}; done | sort -u); do urow $u || exit 9
  for sp in train val; do out=$([ $sp = train ] && echo $ZTR || echo $ZVA); l1=$([ $sp = train ] && echo $L1TR || echo $L1VA)
    [ -f $out ] && { echo "cache present: $out"; continue; }
    $P build_cache.py --model $FULLOBJ --twin $TWINOBJ --l1 $l1 --out $out 2>&1 | grep -E "ENC|saved|rror|Trace|Killed" | cut -c1-300
    [ -f $out ] || { echo "BLOCKED: cache $out not written"; exit 4; }; done; done
echo "caches done at ${SECONDS}s"
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
pids=""; for h in $HEADS; do u=${h%%:*}; pct=${h##*:}; urow $u; HP=$(hpath qrl_f$pct); [ -f $HP ] && { echo "done: $h"; continue; }; mkdir -p $(dirname $HP)
  fr=$(awk -v p=$pct 'BEGIN{printf "%.4f", p/100}')
  ( OMP_NUM_THREADS=2 $P train_heads.py --kind qrl --cache $ZTR --val_cache $ZVA --out $HP --ep_frac $fr --ep_seed $ES --t2g_clip $TCLIP --max_minutes ${HEAD_MAX_MIN:-400} > $(dirname $HP)/train.log 2>&1; r=$?
    grep -E "^(HEAD|VAL|SAVED)|time cap|rror|Trace" $(dirname $HP)/train.log | sed "s/^/[$h] /" | cut -c1-500; exit $r ) & pids="$pids $!"; done
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for h in $HEADS; do urow ${h%%:*}; [ -f $(hpath qrl_f${h##*:}) ] || { echo "missing head $h"; rc=1; }; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
