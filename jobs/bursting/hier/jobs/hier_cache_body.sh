# Dec 9. Body of hier_cache.sbatch (wave 2a): for each lower-level seed in SEEDS (default "42 43 44"), as parallel processes on ONE GPU:
# check that the lower level is finished and residual, make its base folder, and cache its level-1 states and actions over the train split
# (for training) and the val split (validation only). Skips caches that exist. E = environment. Optional CACHE_EXTRA (smoke test only).
source ${HIER_COMMON:-/scratch/js16012/burst_hier/jobs/hier_common.sh} || exit 9
envrow2 ${E:?} || exit 9; cd $R/h_jepa; SECONDS=0; SEEDS=${SEEDS:-42 43 44}
stage "level-1 caches of ${E}_lewm_resid, seeds $SEEDS, node $(cat /proc/sys/kernel/hostname 2>/dev/null)"; command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for ts in $SEEDS; do hrow $E $ts
  [ -f $LEWMOBJ ] || { echo "BLOCKED: seed $ts lower level $LEWMOBJ missing"; exit 3; }
  [ -n "$(eval echo \${LEWMOBJ_OVERRIDE_$ts:-})" ] || [ -f $LEWMD/DONE ] || { echo "BLOCKED: seed $ts lower level has no DONE"; exit 3; }
  rep=$(model_report $LEWMOBJ); echo "seed $ts: $rep"; echo "$rep" | grep -q "mode=resid on_embed=True" || { echo "BLOCKED: seed $ts lower level is not residual"; exit 4; }
  stage_base | sed "s/^/seed $ts: /"; [ ${PIPESTATUS[0]} -eq 0 ] || exit 5
done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
pids=""
for ts in $SEEDS; do hrow $E $ts
  ( flock -w 10800 9 || exit 1
    for sp in val train; do o=${CP}_$sp.pt; [ -f $o ] && { echo "present: $o"; continue; }
      OMP_NUM_THREADS=${THREADS:-4} $P l3_cache.py --split $sp --pretrained $LEWMOBJ --config $CONFIG --level 1 --out $o.tmp ${CACHE_EXTRA:-} 2>&1 | grep -v -i "warn\|deprecat" | grep -E "episodes|saved|rror|Trace|Killed" | cut -c1-220
      [ -f $o.tmp ] && mv $o.tmp $o; echo "$sp cache elapsed=${SECONDS}s"; done ) 9>$CP.lock 2>&1 | sed -u "s/^/[s$ts] /" &
  pids="$pids $!"; done
for p in $pids; do wait $p; done; kill $mon 2>/dev/null; rc=0
for ts in $SEEDS; do hrow $E $ts; for sp in val train; do [ -f ${CP}_$sp.pt ] && echo "cache ok: ${CP}_$sp.pt ($(stat -c %s ${CP}_$sp.pt) bytes)" || { echo "cache MISSING: ${CP}_$sp.pt"; rc=1; }; done; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
