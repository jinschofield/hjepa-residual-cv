# Dec 9. Body of hq_train.sbatch: HIQL (PyTorch port of the OGBench reference) on our training file of E = ant | cube | scene:
# 64-px cache (built once, in this job), 500k steps at batch 256 (resumes; resubmits itself near the time limit), then our
# 50 tasks with planner seeds 42 43 44. Optional: STEPS, BATCH, SEEDS, EVAL=0, MAXRESUB (3), HQ_EXTRA (train args),
# HQ_PREP_EXTRA (prep args), LW_RESROOT/HQ_RUNROOT/HQ_CACHEROOT (smoke tests write elsewhere).
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh
lwrow ${E:?} || exit 9; SEEDS=${SEEDS:-42 43 44}; RESUB=${RESUB:-0}; MAXRESUB=${MAXRESUB:-3}
case $E in ant|cube|scene) ;; *) echo "HIQL is set up for ant, cube and scene only"; exit 9;; esac
HQ=$S/baselines/hiql_port; C=${HQ_CACHEROOT:-$H/hiql_cache}/$E; D=${HQ_RUNROOT:-$HQ/runs}/hiql_$E
MAXF=""; [ $E = ant ] && MAXF="--max-frames 3000000"
cd $R/h_jepa || exit 2; SECONDS=0; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
stage "HIQL $E on $(cat /proc/sys/kernel/hostname) job ${SLURM_JOB_ID:-none} (resubmission $RESUB): cache $C, run $D"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/[gpu $(date +%H:%M)] /"; done ) & mon=$!
trap 'kill $mon 2>/dev/null' EXIT
if [ ! -f $D/DONE ]; then
  [ -f $H/$TRAINH5.h5 ] && [ "$(stat -L -c %s $H/$TRAINH5.h5)" -eq $TRAINBYTES ] || { echo "training file $TRAINH5.h5 missing or of another size"; exit 4; }
  if [ ! -f $C/meta.json ]; then stage "building the 64-px cache from $TRAINH5.h5 (training episodes only) $MAXF"
    $P -W ignore $HQ/hiql_prep.py --h5 $H/$TRAINH5.h5 --out $C $MAXF ${HQ_PREP_EXTRA:-} 2>&1 | grep -E "PREP_DONE|cache exists|rror|Trace|episodes .*frames" | tail -n 5
    [ -f $C/meta.json ] || { echo "cache not built"; exit 5; }; fi
  echo "cache: $(cat $C/meta.json)"
  mkdir -p $D; stage "training (resumes from $D/hiql_full.pt, saved every 25k steps)"
  timeout --signal=TERM ${HQ_TRAIN_SECONDS:-39600} $P -W ignore $HQ/train_hiql.py --env $E --cache $C --out $D ${STEPS:+--steps $STEPS} ${BATCH:+--batch $BATCH} ${HQ_EXTRA:-} 2>&1 \
    | tee -a $D/train.log | grep --line-buffered -E "^\[hiql\]|rror|Trace|Killed|out of memory" | cut -c1-260
  rc=${PIPESTATUS[0]}; echo "train rc=$rc elapsed=${SECONDS}s"
  if [ ! -f $D/DONE ]; then
    if [ $rc -eq 124 ] && [ $RESUB -lt $MAXRESUB ] && [ -n "${SLURM_JOB_ID:-}" ]; then
      j=$(sbatch --parsable -A $SLURM_JOB_ACCOUNT --job-name=$SLURM_JOB_NAME --export=ALL,E=$E,RESUB=$((RESUB+1)) $K/jobs/hq_train.sbatch)
      echo "time limit near: resubmitted as job $j"; exit 0; fi
    echo "training stopped (rc=$rc) and is not finished"; exit 1; fi
fi
[ "${EVAL:-1}" = 1 ] || { echo "rc=0 (no evaluation requested)"; exit 0; }
case $E in cube|scene|ant) [ "${DEV:-cuda}" = cpu ] && export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=${GL_SHIMS:-$S/burst_reacher/shims}/osmesa_shim:${GL_SHIMS:-$S/burst_reacher/shims}/libgl_shim:$LD_LIBRARY_PATH || gl_pick;; esac
stage "evaluation on our tasks: $EVALCFG, seeds $SEEDS (temperature 0, deterministic)"; rc=0; pids=""
for s in $SEEDS; do o=${LW_RESROOT:-$H/results}/hiql_$E/$EVALCFG/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( $P -W ignore $HQ/eval_hiql_on_hjepa_tasks.py --eval-config $EVALCFG --ckpt $D/hiql_final.pt --out $o --seed $s ${EVAL_ARGS:-} 2>&1 \
      | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "^\[hiql-eval\]|success_rate|rror|Traceback|EGL|Killed" | sed -u "s/^/[p$s] /" | cut -c1-240
    exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done
for p in $pids; do wait $p || rc=1; done
echo "RESULT hiql_$E $EVALCFG: $(for s in $SEEDS; do grep -h ^success_rate ${LW_RESROOT:-$H/results}/hiql_$E/$EVALCFG/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
