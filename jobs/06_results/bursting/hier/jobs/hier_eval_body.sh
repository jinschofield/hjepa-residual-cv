# Dec 9. Body of hier_eval.sbatch (and of the Torch smoke test). The policy is the held-length-2 twin, as for every l2o result.
# Before planning it re-runs verify_rlb.py on the twin: level 1 must hash equal to the lower level and be residual. Idempotent per seed.
# BASE=1: a far-goal baseline on the plain lower level (existing l2o arm copied from Torch); the twin's md5 must equal Torch's (base_md5.txt).
source ${HIER_COMMON:-/scratch/js16012/burst_hier/jobs/hier_common.sh} || exit 9
hrow ${E:?} ${TS:-42} || exit 9; ARM=${ARM:?}; IFS='|' read -r EVC TAG TF OV <<< "$(evalrow ${EVI:?})"; [ -n "$EVC" ] || { echo "no evaluation $EVI for $E"; exit 9; }
if [ -n "${BASE:-}" ]; then FULL=$(basename_ $E $ARM $TS); else FULL=$(armname $E $ARM $TS); fi; T=${FULL}_fd2; POL=$H/ckpts/$ENVDIR/$T/seed42/${T}_object.ckpt; cd $R/h_jepa; SECONDS=0
stage "$T | $EVC | tag $TAG | overrides [${OV//,/ }] ${EVAL_EXTRA:-} | node $(cat /proc/sys/kernel/hostname 2>/dev/null)"
[ -f $POL ] || { echo "twin $POL missing (the training job makes it)"; exit 3; }
[ -f $TF ] || { echo "BLOCKED: task file $R/h_jepa/$TF missing"; exit 7; }
if [ -n "${BASE:-}" ]; then want=$(grep " ckpts/$ENVDIR/$T/seed42/${T}_object.ckpt$" $KH/base_md5.txt | cut -d' ' -f1); have=$(md5sum < $POL | cut -d' ' -f1)
  [ -n "$want" ] && [ "$want" = "$have" ] && echo "baseline twin equals Torch's (md5 $have)" || { echo "BLOCKED: baseline twin md5 $have, Torch's ${want:-not listed}"; exit 4; }
else CUDA_VISIBLE_DEVICES= $P $JH/verify_rlb.py $LEWMOBJ $POL:$(armkind $ARM) 2>&1 | grep -E "^(OK|FAIL|VERIFY|LOWER)" | cut -c1-300; [ ${PIPESTATUS[0]} -eq 0 ] || { echo "BLOCKED: level-1 check failed"; exit 4; }; fi
[ "${HJEPA_DEVICE:-cuda}" = cpu ] || gl_pick
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
pids=""; for s in ${PSEEDS:-42 43 44}; do o=$H/results/$T/$TAG/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( for attempt in 1 2 3; do OMP_NUM_THREADS=${THREADS:-4} $P eval.py --config-name $EVC policy=$POL seed=$s output.dir=$o ${OV//,/ } ${EVAL_EXTRA:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" \
      | grep --line-buffered -E "success_rate|rror|Traceback|[Aa]bort|Killed|CUDA|EGL|shard" | sed -u "s/^/[p$s] /" | cut -c1-260; rc=${PIPESTATUS[0]}; [ $rc -ne 134 ] && break; done; exit $rc ) & pids="$pids $!"; done
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
[ -n "${HJEPA_SHARD:-}" ] || for s in ${PSEEDS:-42 43 44}; do [ -f $H/results/$T/$TAG/p$s/metrics.yaml ] || rc=1; done
echo "RESULT $T $TAG: $(for s in ${PSEEDS:-42 43 44}; do grep -h ^success_rate $H/results/$T/$TAG/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
