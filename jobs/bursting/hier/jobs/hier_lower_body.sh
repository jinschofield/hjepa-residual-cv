# Dec 9. Body of hier_lower.sbatch (wave 1): single-level lower level <E>_lewm_resid (VAR=resid) or <E>_lewm (VAR=ord, mode full) at seed TS
# (43 or 44), with the recipe of the SAME model at seed 42 read from its saved config.yaml (epochs, batch), so the seeds differ only in the
# seed; same command shape as burst_lower's train_args. After training, the new config.yaml must equal seed 42's except for the seed and the
# run folder, or the job fails. Then the flat-planner evaluation of burst_lower (FLATCFG, planner seeds 42 43 44 packed on the GPU) into
# $H/results/<model>_s<TS>/<FLATCFG>/p<seed>. Idempotent: a finished model is not retrained, finished planner seeds are skipped.
# E, TS, VAR (default resid). Optional OVERRIDES (appended; smoke test only), EVAL=0 (no evaluation), PSEEDS. Resumes from lightning_resume.
source ${HIER_COMMON:-/scratch/js16012/burst_hier/jobs/hier_common.sh} || exit 9
envrow2 ${E:?} || exit 9; TS=${TS:?}; [ $TS != 42 ] || { echo "seed 42 is the reference, not trained here"; exit 9; }; VAR=${VAR:-resid}; lowervars
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd $R/h_jepa; SECONDS=0
lower_recipe || { echo "BLOCKED: no seed-42 $LN to copy the recipe from"; exit 3; }
RECIPE="config=$CONFIG epochs=$LEP batch=$LBS extra=[$(extra_for $VAR)] seed=$TS (recipe of $LN seed 42)"
stage "$LN seed $TS on $(cat /proc/sys/kernel/hostname 2>/dev/null): $RECIPE"; command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
if [ ! -f $LD/DONE ]; then
  for f in $TRAINH5 $VALH5; do [ -f $H/$f.h5 ] || { echo "missing dataset $H/$f.h5"; exit 4; }; done
  if ls $LD/*_object.ckpt >/dev/null 2>&1 && [ ! -d $LD/lightning_resume ]; then echo "a checkpoint this recipe did not make is in $LD; not overwriting it"; exit 5; fi
  if [ -f $LD/RECIPE.txt ] && [ "$(cat $LD/RECIPE.txt)" != "$RECIPE" ]; then echo "recipe differs from the one this model was started with: $(cat $LD/RECIPE.txt)"; exit 6; fi
  mkdir -p $LD; echo "$RECIPE" > $LD/RECIPE.txt
  [ "${TL_DEV:-cuda}" = cpu ] || $P -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || { echo "GPU_FAIL"; exit 1; }
  echo "CMD main_hjepa.py $(lower_args) ${OVERRIDES:-}"
  $P main_hjepa.py $(lower_args) ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -v "^\s*$" | tr '\r' '\n' | grep --line-buffered -E "Epoch [0-9]+/[0-9]+ .*(000|999)/|done in|rror|Trace|Killed|saved|out of memory" | cut -c1-220
  rc=${PIPESTATUS[0]}; echo "train rc=$rc elapsed=${SECONDS}s"
  [ $rc -eq 0 ] && [ -f $LOBJ ] && echo "$(date) rc=0 $RECIPE" > $LD/DONE
  [ -f $LD/DONE ] || exit 1
fi
d=$(diff <(grep -v -E "^(seed|subdir|output_model_name):" $H/ckpts/$ENVDIR/$LN/seed42/config.yaml) <(grep -v -E "^(seed|subdir|output_model_name):" $LD/config.yaml))
[ -z "$d" ] && echo "config.yaml equals seed 42's apart from the seed" || { echo "CONFIG DIFFERS from seed 42:"; echo "$d" | head -20; [ -n "${ALLOW_DIFF:-}" ] || exit 8; }
rep=$(model_report $LOBJ); echo "$rep"
if [ $VAR = resid ]; then echo "$rep" | grep -q "mode=resid on_embed=True" || { echo "NOT residual"; exit 4; }
else echo "$rep" | grep -q "factored=True" && { echo "the ordinary model is factored"; exit 4; }; fi
[ "${EVAL:-1}" = 1 ] || { kill $mon 2>/dev/null; echo "rc=0 elapsed=${SECONDS}s (no evaluation)"; exit 0; }
stage "flat planner on $LN seed $TS: $FLATCFG, planner seeds ${PSEEDS:-42 43 44}"; [ "${HJEPA_DEVICE:-cuda}" = cpu ] || gl_pick; rc=0; pids=""
TF=assets/eval_trajs/$TASKDIR/$TASKFILE; [ -f $TF ] || { echo "BLOCKED: task file $TF missing"; exit 7; }
for s in ${PSEEDS:-42 43 44}; do o=$LRES/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( $P eval.py --config-name $FLATCFG policy=$LOBJ seed=$s output.dir=$o ${EVAL_EXTRA:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|rror|Traceback|EGL|CUDA|Killed|shard" | sed -u "s/^/[p$s] /" | cut -c1-260; exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done
for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
[ -n "${HJEPA_SHARD:-}" ] || for s in ${PSEEDS:-42 43 44}; do [ -f $LRES/p$s/metrics.yaml ] || rc=1; done
echo "RESULT $LN seed $TS $FLATCFG: $(for s in ${PSEEDS:-42 43 44}; do grep -h ^success_rate $LRES/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
