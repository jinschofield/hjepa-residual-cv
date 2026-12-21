# Dec 9. Body of lw_train.sbatch (TRAIN=1: train, then evaluate) and lw_eval.sbatch (TRAIN=0: evaluate only).
# E = pusht | fourroom | cube | reacher | scene | ant.  Optional: SPE (batches per epoch, default $SPE_DEFAULT; 0 = their full
# epochs), EVAL=0 (no evaluation), SEEDS (default "42 43 44"), RESUB (resubmission count, set by the job itself), MAXRESUB (3).
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh
lwrow ${E:?} || exit 9; method_row $E || exit 9; SPE=${SPE:-$SPE_DEFAULT}; NW=${NW:-10}; SEEDS=${SEEDS:-42 43 44}; RESUB=${RESUB:-0}; MAXRESUB=${MAXRESUB:-3}
[ -n "${LW_RUN_PREFIX:-}" ] && ! { [ $E = pusht ] && [ $METHOD = lewam ]; } && RUN=$LW_RUN_PREFIX$RUN     # smoke tests train under another name
case ${LWVAR:-} in    # Dec 9 planner variants of a LeWAM checkpoint (evaluation only)
  gauss)      LW_TAG=_gaussprop;   EVAL_ARGS="--proposals gaussian ${EVAL_ARGS:-}";;                       # no policy: N(0,1) proposals, their K/steps/tr
  ourplanner) LW_TAG=_ourplanner;  EVAL_ARGS="--proposals gaussian --num-proposals 800 --grad-steps 90 --grad-lr 0.05 --grad-tr 0 --exec-actions 10 ${EVAL_ARGS:-}";;   # LeWAM dynamics, our planner's numbers
  "") ;; *) echo "unknown LWVAR $LWVAR"; exit 9;;
esac
D=$CK/$RUN; SECONDS=0; cd $R/h_jepa || exit 2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
stage "$METHOD $E on $(cat /proc/sys/kernel/hostname) job ${SLURM_JOB_ID:-none} (resubmission $RESUB): run $D"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed "s/^/[gpu $(date +%H:%M)] /"; done ) & mon=$!
trap 'kill $mon 2>/dev/null' EXIT

if [ "${TRAIN:-0}" = 1 ] && [ ! -f $D/DONE ]; then
  [ $E = pusht ] && [ $METHOD = lewam ] && { echo "Push-T LeWAM uses the released checkpoint; nothing to train"; exit 3; }
  for f in $TRAINH5; do [ -f $H/$f.h5 ] || { echo "missing dataset $H/$f.h5"; exit 4; }; done
  [ "$(stat -L -c %s $H/$TRAINH5.h5)" -eq $TRAINBYTES ] || { echo "$TRAINH5.h5 has a different size from Torch's ($TRAINBYTES bytes)"; exit 4; }
  [ -f $D/collapse_killed ] && { echo "their collapse stop fired before: $(cat $D/collapse_killed)"; exit 5; }
  RECIPE="$METHOD gr.yaml data=$TRAINH5 px=$PX spe=$SPE val_steps=${LEWAM_VAL_STEPS:-200} seed=42"
  if [ -f $D/RECIPE.txt ] && [ "$(cat $D/RECIPE.txt)" != "$RECIPE" ]; then echo "recipe differs from the one this run started with: $(cat $D/RECIPE.txt)"; exit 6; fi
  mkdir -p $D; echo "$RECIPE" > $D/RECIPE.txt
  stage "training: $RECIPE (resumes from $D/lewam_full.pt, written after every epoch)"
  # stop 45 minutes before the job's limit so the epoch file is safe, then resubmit this job (at most MAXRESUB times)
  TL=$(( ${LW_TRAIN_SECONDS:-38700} ))
  timeout --signal=TERM $TL $P -W ignore $PORT/train_lewam_ours.py $(lw_train_args) 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | tee $D/train_${SLURM_JOB_ID:-local}.log | grep --line-buffered -E "^\[lewam\]|^\[ours\]|rror|Trace|Killed|out of memory" | cut -c1-260
  rc=${PIPESTATUS[0]}; echo "train rc=$rc elapsed=${SECONDS}s"
  if [ $rc -eq 0 ] && grep -q "^\[lewam\] DONE" $D/train_${SLURM_JOB_ID:-local}.log; then echo "$(date) rc=0 $RECIPE" > $D/DONE
  elif [ -f $D/collapse_killed ]; then echo "COLLAPSE: $(cat $D/collapse_killed)"; exit 5
  elif [ $rc -eq 124 ] && [ $RESUB -lt $MAXRESUB ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    j=$(sbatch --parsable -A $SLURM_JOB_ACCOUNT --job-name=$SLURM_JOB_NAME --export=ALL,E=$E,METHOD=$METHOD,SPE=$SPE,RESUB=$((RESUB+1)) $K/jobs/lw_train.sbatch)
    echo "time limit near: resubmitted as job $j (resubmission $((RESUB+1)) of at most $MAXRESUB)"; exit 0
  else echo "training stopped (rc=$rc) and is not finished"; exit 1; fi
fi
[ -f $D/lewam_best.pt ] || { echo "no checkpoint $D/lewam_best.pt"; exit 3; }
[ "${EVAL:-1}" = 1 ] || { echo "rc=0 elapsed=${SECONDS}s (evaluation is a separate job)"; exit 0; }

T=$R/h_jepa/assets/eval_trajs
if [ ! -f $T/$TASKDIR/$TASKFILE ]; then
  [ -f $K/eval_trajs/$TASKDIR/$TASKFILE ] || { echo "missing task file $T/$TASKDIR/$TASKFILE (and not in the bundle)"; exit 7; }
  mkdir -p $H/eval_trajs/$TASKDIR && cp -n $K/eval_trajs/$TASKDIR/$TASKFILE $H/eval_trajs/$TASKDIR/ && echo "installed task file $TASKDIR/$TASKFILE into $H/eval_trajs"
  [ -f $T/$TASKDIR/$TASKFILE ] || { echo "task file still not visible at $T/$TASKDIR/$TASKFILE"; exit 7; }
fi
case $E in cube|scene|reacher|ant) gl_pick;; esac
# Reacher: the standard tolerance (0.05 rad) and the hard one (0.015 rad), as for our own Reacher models
if [ $E = reacher ]; then VARIANTS="${LW_TAG:-}_o25:0.05 ${LW_TAG:-}_hard_o25:0.015"; else VARIANTS="${LW_TAG:-}:"; fi   # LW_TAG: result-folder tag of a variant
stage "evaluation on our tasks: $EVALCFG, planner seeds $SEEDS, h0 ${H0:-goal_offset/5}, packed on one GPU"
rc=0; pids=""
for v in $VARIANTS; do tag=${v%%:*}; tol=${v##*:}
  for s in $SEEDS; do o=$(resdir $E $EVALCFG "$tag" $s); [ -f $o/metrics.yaml ] && { echo "done: $EVALCFG$tag p$s"; continue; }; mkdir -p $o
    ( [ -n "$tol" ] && export REACHER_QPOS_TOL=$tol
      $P -W ignore $PORT/eval_lewam_on_hjepa_tasks.py --eval-config $EVALCFG --run-dir $D --out $o --seed $s ${H0:+--h0 $H0} $EVAL_MODE ${EVAL_ARGS:-} 2>&1 \
        | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "^\[adapter\]|^\[plan\]|success_rate|rror|Traceback|EGL|CUDA|Killed" | sed -u "s/^/[$tag p$s] /" | cut -c1-260
      exit ${PIPESTATUS[0]} ) & pids="$pids $!"
  done
done
for p in $pids; do wait $p || rc=1; done
for v in $VARIANTS; do tag=${v%%:*}
  echo "RESULT ${MPFX}_$E $EVALCFG$tag: $(for s in $SEEDS; do grep -h ^success_rate $(resdir $E $EVALCFG "$tag" $s)/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
