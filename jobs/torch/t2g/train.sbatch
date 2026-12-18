#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 13 T2G study: unit tests (CPU); level-2 latent caches (train + val) of each unit; heads KINDS ("t2g", "qrl" or both) of UNITS packed
# on ONE GPU. T2G: --t2g_clip per env (24 AntMaze/FourRoom, 16 Push-T/Cube), 5 epochs. QRL: snapshot defaults, 3e5 steps or 400 min.
# SMOKE=1 -> 30 episodes, tiny heads, 200 steps, *_smoke outputs (CPU ok: DEV=cpu). Idempotent (cache / head present = skip).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
source /scratch/js16012/tmp/bypass/t2g/units.sh
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) if [ -z "$RESUB" ]; then echo "bad node $(hostname -s): resubmitting once"; sbatch --export=ALL,RESUB=1 --job-name=${SLURM_JOB_NAME} "$0"; fi; exit 99;; esac
cd $CODE; SECONDS=0; U=${UNITS:-$UNITS_ALL}; KR=${KINDS:-t2g}; DEVA=""; [ -n "${DEV:-}" ] && DEVA="--device $DEV"
echo "t2g train | units [$U] | kinds [$KR] | smoke=${SMOKE:-0} | node $(hostname -s)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
CUDA_VISIBLE_DEVICES= $P tests/test_heads.py 2>&1 | tail -14; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "BLOCKED: unit tests failed"; exit 6; }
ME=""; [ -n "${SMOKE:-}" ] && ME="--max_episodes 30"
for u in $U; do urow $u || exit 9
  for sp in train val; do out=$([ $sp = train ] && echo $ZTR || echo $ZVA); l1=$([ $sp = train ] && echo $L1TR || echo $L1VA)
    [ -f $out ] && { echo "cache present: $out"; continue; }
    $P build_cache.py --model $FULLOBJ --twin $TWINOBJ --l1 $l1 --out $out $ME $DEVA 2>&1 | grep -E "ENC|saved|rror|Trace|Killed" | cut -c1-300
    [ -f $out ] || { echo "BLOCKED: cache $out not written"; exit 4; }; done; done
echo "caches done at ${SECONDS}s"
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
pids=""; for u in $U; do urow $u; for k in $KR; do HP=$(hpath $k); [ -f $HP ] && { echo "done: $u $k"; continue; }; mkdir -p $(dirname $HP)
  X="--t2g_clip $TCLIP"; [ $k = qrl ] && X="$X --max_minutes ${HEAD_MAX_MIN:-400}"
  ( OMP_NUM_THREADS=2 $P train_heads.py --kind $k --cache $ZTR --val_cache $ZVA --out $HP $X $DEVA ${SMOKE:+--smoke} > $(dirname $HP)/train.log 2>&1; r=$?
    grep -E "^(HEAD|VAL|SAVED)|time cap|rror|Trace" $(dirname $HP)/train.log | sed "s/^/[$u $k] /" | cut -c1-700; exit $r ) & pids="$pids $!"; done; done
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for u in $U; do urow $u; for k in $KR; do [ -f $(hpath $k) ] || { echo "missing head $u $k"; rc=1; }; done; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
