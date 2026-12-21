# Dec 9. Body of hier_train.sbatch (wave 2b): level 2 on the FROZEN residual lower level. One process per (arm, seed) on ONE GPU; the chain
# submits one arm x seeds 42 43 44 per job (3 processes). Training seed TS sits on lower-level seed TS (cache and base of that seed).
# E = environment; ARMS_RUN (default all four); SEEDS (default "42 43 44"). Optional THREADS (default 3), TRAIN_EXTRA (smoke test only).
# Steps per seed: lower level finished and residual -> base folder -> cache present (built here under a lock if missing) -> train (resumes
# from resume.pt after a requeue) -> held-length-2 twin -> verify_rlb.py (level-1 hash equal to that seed's lower level, modes as required).
source ${HIER_COMMON:-/scratch/js16012/burst_hier/jobs/hier_common.sh} || exit 9
envrow2 ${E:?} || exit 9; RUN=${ARMS_RUN:-$ARMS}; SEEDS=${SEEDS:-42 43 44}; cd $R/h_jepa; SECONDS=0; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stage "rlb level 2 | env $E | arms: $RUN | seeds: $SEEDS | node $(cat /proc/sys/kernel/hostname 2>/dev/null)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ "${TL_DEV:-cuda}" != cpu ]; then $P -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || { echo "GPU_FAIL"; exit 1; }; fi
for ts in $SEEDS; do hrow $E $ts
  [ -f $LEWMOBJ ] || { echo "BLOCKED: seed $ts lower level $LEWMOBJ missing"; exit 3; }
  [ -n "$(eval echo \${LEWMOBJ_OVERRIDE_$ts:-})" ] || [ -f $LEWMD/DONE ] || { echo "BLOCKED: seed $ts lower level has no DONE"; exit 3; }
  rep=$(model_report $LEWMOBJ); echo "seed $ts: $rep"; echo "$rep" | grep -q "mode=resid on_embed=True" || { echo "BLOCKED: seed $ts lower level is not residual"; exit 4; }
  stage_base | sed "s/^/seed $ts: /"; [ ${PIPESTATUS[0]} -eq 0 ] || exit 5
  ( flock -w 10800 9 || exit 1; for sp in val train; do o=${CP}_$sp.pt; [ -f $o ] && continue; echo "seed $ts: building $o (the cache job should have)"
      $P l3_cache.py --split $sp --pretrained $LEWMOBJ --config $CONFIG --level 1 --out $o.tmp ${CACHE_EXTRA:-} 2>&1 | grep -E "saved|rror|Trace" | cut -c1-200; [ -f $o.tmp ] && mv $o.tmp $o; done ) 9>$CP.lock
  for sp in val train; do [ -f ${CP}_$sp.pt ] || { echo "cache ${CP}_$sp.pt missing"; exit 6; }; done
done

stage "training (one process per arm and seed on this GPU; each resumes from its resume.pt)"
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
pids=""
for ts in $SEEDS; do hrow $E $ts; for arm in $RUN; do FULL=$(armname $E $arm $ts); D=$H/ckpts/$ENVDIR/$FULL/seed42; [ -f $D/DONE ] && { echo "trained: $FULL"; continue; }
  echo "CMD [$arm s$ts] TRAIN_SEED=$ts train_l3.py $(l2args $arm) ${TRAIN_EXTRA:-}"
  ( TRAIN_SEED=$ts OMP_NUM_THREADS=${THREADS:-3} MKL_NUM_THREADS=${THREADS:-3} $P train_l3.py $(l2args $arm) ${TRAIN_EXTRA:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" \
      | grep --line-buffered -E "step [0-9]*000/|epoch [0-9]+:|rror|Trace|saved|mode |resumed|factored|Killed|memory|denormal|training seed" | sed -u "s/^/[$arm s$ts] /" | cut -c1-260
    exit ${PIPESTATUS[0]} ) & pids="$pids $!"
done; done
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null

stage "held-length-2 twins (the evaluated objects) and the level-1 check"
for ts in $SEEDS; do hrow $E $ts; objs=""
  for arm in $RUN; do FULL=$(armname $E $arm $ts); D=$H/ckpts/$ENVDIR/$FULL/seed42; T=${FULL}_fd2; TO=$H/ckpts/$ENVDIR/$T/seed42/${T}_object.ckpt
    [ -f $D/DONE ] || { echo "$FULL: not finished"; rc=1; continue; }
    [ -f $TO ] || CUDA_VISIBLE_DEVICES= CKPT_SEED=42 HJEPA_CKPT_ENV=$ENVDIR $P make_forced_dur.py $FULL $T 2 2>&1 | grep -E "saved|rror|Trace"
    objs="$objs $D/${FULL}_object.ckpt:$(armkind $arm)"; [ -f $TO ] && objs="$objs $TO:$(armkind $arm)" || { echo "$T: twin missing"; rc=1; }
  done
  if [ -n "$objs" ]; then CUDA_VISIBLE_DEVICES= $P $JH/verify_rlb.py $LEWMOBJ $objs 2>&1 | grep -v -i "warn" | tee -a $H/ckpts/$ENVDIR/${E}_rlb_s${ts}_VERIFY.txt; [ ${PIPESTATUS[0]} -eq 0 ] || rc=1; fi
done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
