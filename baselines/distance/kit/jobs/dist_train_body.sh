# Dec 11. Body of dist_train.sbatch. UNITS = "env:seed" list ('+' or blank separated; default every training unit: fourroom:42 ant:42 ant:43 ant:44).
# (0) unit tests (CPU, seconds); (1) per unit, the level-2 latent caches of that plain model on the training and validation splits
# (build_cache.py, one after another; skipped if present); (2) EVERY head of EVERY unit at once on ONE GPU (12 processes for the full set:
# about 1.5 GB of latents each on the GPU for AntMaze). Each head stops at 3e5 steps or HEAD_MAX_MIN minutes (default 420 when packed).
# SMOKE=1: 30 episodes, tiny heads, 200 steps, outputs *_smoke. Idempotent per head (head.pt present = done).
source ${DIST_COMMON:-/scratch/js16012/burst_dist/jobs/dist_common.sh} || exit 9
cd $CODE; SECONDS=0; KR=$(echo ${KINDS_RUN:-$KINDS} | tr "+" " "); U=$(echo ${UNITS:-$(train_units)} | tr "+" " ")
stage "distance heads | units [$U] | kinds [$KR] | smoke=${SMOKE:-0} | node $(cat /proc/sys/kernel/hostname 2>/dev/null)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CUDA_VISIBLE_DEVICES= $P tests/test_heads.py 2>&1 | tail -3; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "BLOCKED: unit tests failed"; exit 6; }
ME=""; [ -n "${SMOKE:-}" ] && ME="--max_episodes 30"
for u in $U; do IFS=: read -r e t <<< "$u"; drow $e $t || exit 9
  md5check "ckpts/$ENVDIR/$FULL/\|ckpts/$ENVDIR/$TWIN/\|l3cache/$(basename $L1TR)\|l3cache/$(basename $L1VA)" || { echo "BLOCKED: inputs of $u differ from Torch's (see above)"; exit 5; }
  for sp in train val; do out=$([ $sp = train ] && echo $ZTR || echo $ZVA); l1=$([ $sp = train ] && echo $L1TR || echo $L1VA)
    [ -f $out ] && { echo "cache present: $out"; continue; }
    $P build_cache.py --model $FULLOBJ --twin $TWINOBJ --l1 $l1 --out $out $ME 2>&1 | grep -E "ENC|saved|rror|Trace|Killed" | cut -c1-300
    [ -f $out ] || { echo "BLOCKED: cache $out not written"; exit 4; }; done; done
echo "caches done at ${SECONDS}s"
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
n=0; for u in $U; do for k in $KR; do n=$((n + 1)); done; done; MM=${HEAD_MAX_MIN:-$([ $n -gt 3 ] && echo 420 || echo 200)}
pids=""; for u in $U; do IFS=: read -r e t <<< "$u"; drow $e $t
  for k in $KR; do o=$(headpath $k); [ -f $o ] && { echo "done: $u $k"; continue; }; mkdir -p $(dirname $o)
    ( OMP_NUM_THREADS=1 $P train_heads.py --kind $k --cache $ZTR --val_cache $ZVA --out $o --max_minutes $MM ${SMOKE:+--smoke} ${HEAD_EXTRA:-} > $(dirname $o)/train.log 2>&1; r=$?
      grep -E "^(HEAD|VAL|SAVED)|time cap|rror|Trace" $(dirname $o)/train.log | sed "s/^/[$u $k] /" | cut -c1-400; exit $r ) & pids="$pids $!"; done; done
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for u in $U; do IFS=: read -r e t <<< "$u"; drow $e $t; for k in $KR; do [ -f $(headpath $k) ] || { echo "missing head $u $k"; rc=1; }; done; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
