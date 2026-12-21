# Dec 8. Body of b_lower.sbatch (TRAIN=1) and b_lower_eval.sbatch (TRAIN=0). E = environment, VAR = ord | resid.
source /scratch/js16012/burst_lower/jobs/common.sh
envrow ${E:?} || exit 9; VAR=${VAR:?}; NAME=$(modelname $E $VAR); EXTRA=$(extra_for $VAR); EPOCHS=${EPOCHS:-$DEF_EPOCHS}; BATCH=${BATCH:-64}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; D=$H/ckpts/$ENVDIR/$NAME/seed42; cd $R/h_jepa; SECONDS=0
RECIPE="config=$CONFIG epochs=$EPOCHS batch=$BATCH extra=[$EXTRA] seed=42"
stage "$NAME on $(cat /proc/sys/kernel/hostname): $RECIPE"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -f $D/DONE ]; then
  [ "${TRAIN:-1}" = 1 ] || { echo "model $NAME is not trained"; exit 3; }
  for f in $TRAINH5 $VALH5; do [ -f $H/$f.h5 ] || { echo "missing dataset $H/$f.h5"; exit 4; }; done
  if ls $D/*_object.ckpt >/dev/null 2>&1 && [ ! -d $D/lightning_resume ]; then echo "a checkpoint that this recipe did not make is in $D; not overwriting it"; exit 5; fi
  if [ -f $D/RECIPE.txt ] && [ "$(cat $D/RECIPE.txt)" != "$RECIPE" ]; then echo "recipe differs from the one this model was started with: $(cat $D/RECIPE.txt)"; exit 6; fi
  mkdir -p $D; echo "$RECIPE" > $D/RECIPE.txt
  $P -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || { echo "GPU_FAIL"; exit 1; }
  stage "training (resumes from $D/lightning_resume/last.ckpt if present; a resume file is written every 2000 steps)"
  $P main_hjepa.py $(train_args) ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -v "^\s*$" | tr '\r' '\n' | grep --line-buffered -E "Epoch [0-9]+/[0-9]+ .*(000|999)/|done in|rror|Trace|Killed|saved|out of memory" | cut -c1-220
  rc=${PIPESTATUS[0]}; echo "train rc=$rc elapsed=${SECONDS}s"
  [ $rc -eq 0 ] && ls $D/*_object.ckpt >/dev/null 2>&1 && echo "$(date) rc=0 $RECIPE" > $D/DONE
  [ -f $D/DONE ] || exit 1
fi
model_report $D/${NAME}_object.ckpt
[ "${EVAL:-1}" = 1 ] || { echo "rc=0 elapsed=${SECONDS}s (evaluation is a separate job)"; exit 0; }
stage "lower level alone: $FLATCFG, planner seeds 42 43 44"; gl_pick; rc=0; pids=""
[ -f assets/eval_trajs/$TASKDIR/$TASKFILE ] || { echo "missing task file assets/eval_trajs/$TASKDIR/$TASKFILE"; exit 7; }
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
for s in 42 43 44; do o=$H/results/$NAME/$FLATCFG/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( $P eval.py --config-name $FLATCFG policy=$D/${NAME}_object.ckpt seed=$s output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|rror|Traceback|EGL|CUDA|Killed" | sed -u "s/^/[p$s] /" | cut -c1-260; exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done
for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
echo "RESULT $NAME $FLATCFG: $(for s in 42 43 44; do grep -h ^success_rate $H/results/$NAME/$FLATCFG/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
