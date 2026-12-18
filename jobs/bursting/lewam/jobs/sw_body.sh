# Dec 9. Body of sw_train.sbatch: a world model trained WITHOUT goal conditioning, with stable-worldmodel 0.1.1's own
# training scripts (the code LeWM's paper used for these baselines), on OUR training file; then our 50 tasks, planner
# seeds 42 43 44, with LeWM's published CEM (cem_lewm) and, where affordable, our gradient planner (ours).
#   METHOD=dinowm E=pusht       DINO-WM (frozen DINOv2-small patches + causal predictor, proprio and action encoders)
#   METHOD=pldm   E=fourroom|ant PLDM (ViT-tiny from scratch, VICReg-style variance/covariance + temporal losses)
# Optional: EPOCHS, LTB (batches per epoch cap), PLANNERS, SEEDS, EVAL=0, TRAIN_EXTRA, EVAL_ARGS, MAXRESUB,
#   SW_HOME/LW_RESROOT (smoke tests), DEV=cpu (smoke).
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh
lwrow ${E:?} || exit 9; SW=$S/baselines/swm011; SEEDS=${SEEDS:-42 43 44}; RESUB=${RESUB:-0}; MAXRESUB=${MAXRESUB:-3}; NW=${NW:-10}
case ${METHOD:?}:$E in
  dinowm:pusht) SCRIPT=prejepa.py; EPOCHS=${EPOCHS:-4}; PLANNERS=${PLANNERS:-cem_lewm}
     TA="dataset_name=$H/$TRAINH5.h5 batch_size=${BS:-32} num_workers=$NW trainer.max_epochs=$EPOCHS";;
  pldm:fourroom|pldm:ant) SCRIPT=pldm.py; EPOCHS=${EPOCHS:-10}; PLANNERS=${PLANNERS:-cem_lewm ours}; [ $E = ant ] && LTB=${LTB:-12000}
     TA="data.dataset.name=$H/$TRAINH5.h5 data.dataset.keys_to_load=[pixels,action] data.dataset.keys_to_cache=[action] num_workers=$NW loader.num_workers=$NW trainer.max_epochs=$EPOCHS";;
  *) echo "METHOD=$METHOD E=$E is not set up (dinowm: pusht; pldm: fourroom, ant)"; exit 9;;
esac
RUN=${METHOD}_$E; export STABLEWM_HOME=${SW_HOME:-$SW/home}; D=$STABLEWM_HOME/checkpoints/$RUN; mkdir -p $D
export HF_HOME=$S/hf_home TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
SECONDS=0; stage "$METHOD on $E, $(cat /proc/sys/kernel/hostname) job ${SLURM_JOB_ID:-none} (resubmission $RESUB): $D"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/[gpu $(date +%H:%M)] /"; done ) & mon=$!
trap 'kill $mon 2>/dev/null' EXIT
last_w() { ls $D/weights_epoch_*.pt 2>/dev/null | sed 's/.*_\([0-9]*\)\.pt/\1/' | sort -n | tail -1; }
if [ ! -f $D/DONE ]; then
  [ -f $H/$TRAINH5.h5 ] && [ "$(stat -L -c %s $H/$TRAINH5.h5)" -eq $TRAINBYTES ] || { echo "training file $H/$TRAINH5.h5 missing or of another size (Push-T: see README_FIRST)"; exit 4; }
  RECIPE="$METHOD $SCRIPT $TA ${LTB:+trainer.limit_train_batches=$LTB} ${TRAIN_EXTRA:-}"
  if [ -f $D/RECIPE.txt ] && [ "$(cat $D/RECIPE.txt)" != "$RECIPE" ]; then echo "recipe differs from the one this run started with: $(cat $D/RECIPE.txt)"; exit 6; fi
  echo "$RECIPE" > $D/RECIPE.txt
  stage "training with stable-worldmodel 0.1.1 ($SCRIPT, unchanged); resumes from $D/${RUN}_weights.ckpt"
  cd $D || exit 2
  # the 0.1.1 package shadows our vendored stable_worldmodel in THIS process only (training never imports our harness)
  timeout --signal=TERM ${SW_TRAIN_SECONDS:-39600} env PYTHONPATH=$SW/shadow $P -W ignore $SW/scripts/train/$SCRIPT $TA \
      output_model_name=$RUN subdir=$RUN trainer.devices=1 trainer.strategy=auto ${LTB:+trainer.limit_train_batches=$LTB} \
      wandb.enabled=false hydra.run.dir=$D/hydra ${TRAIN_EXTRA:-} 2>&1 | tee -a $D/train.log \
      | grep --line-buffered -E "Epoch [0-9]+.*(000|999)/|Trace|Error|rror:|Killed|out of memory|saved|Loading dataset" | tr '\r' '\n' | cut -c1-220
  rc=${PIPESTATUS[0]}; echo "train rc=$rc elapsed=${SECONDS}s last saved epoch: $(last_w)"
  if [ $rc -eq 0 ] && [ "$(last_w)" = "$EPOCHS" ]; then echo "$(date) $RECIPE" > $D/DONE
  elif [ $rc -eq 124 ] && [ $RESUB -lt $MAXRESUB ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    j=$(sbatch --parsable -A $SLURM_JOB_ACCOUNT --job-name=$SLURM_JOB_NAME --export=ALL,E=$E,METHOD=$METHOD,RESUB=$((RESUB+1)) $K/jobs/sw_train.sbatch)
    echo "time limit near: resubmitted as job $j"; exit 0
  else echo "training stopped (rc=$rc) and is not finished"; exit 1; fi
fi
[ "${EVAL:-1}" = 1 ] || { echo "rc=0 (no evaluation requested)"; exit 0; }
cd $R/h_jepa || exit 2
[ -f assets/eval_trajs/$TASKDIR/$TASKFILE ] || { [ -f $K/eval_trajs/$TASKDIR/$TASKFILE ] && mkdir -p $H/eval_trajs/$TASKDIR && cp -n $K/eval_trajs/$TASKDIR/$TASKFILE $H/eval_trajs/$TASKDIR/; }
[ -f assets/eval_trajs/$TASKDIR/$TASKFILE ] || { echo "missing task file assets/eval_trajs/$TASKDIR/$TASKFILE"; exit 7; }
case $E in cube|scene|reacher|ant) [ "${DEV:-cuda}" = cpu ] && export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=${GL_SHIMS:-$S/burst_reacher/shims}/osmesa_shim:${GL_SHIMS:-$S/burst_reacher/shims}/libgl_shim:$LD_LIBRARY_PATH || gl_pick;; esac
stage "evaluation: $EVALCFG, planners [$PLANNERS], seeds $SEEDS, packed on one GPU"; rc=0; pids=""
for pl in $PLANNERS; do for s in $SEEDS; do o=${LW_RESROOT:-$H/results}/$RUN/${EVALCFG}_$pl/p$s; [ -f $o/metrics.yaml ] && { echo "done: $pl p$s"; continue; }; mkdir -p $o
  ( $P -W ignore $SW/eval_swm011_on_hjepa_tasks.py --eval-config $EVALCFG --run-dir $D --normalizer $SW/normalizers/$E.pt --planner $pl \
      --out $o --seed $s ${EVAL_ARGS:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" \
      | grep --line-buffered -E "^\[swm011\]|success_rate|rror|Traceback|EGL|Killed" | sed -u "s/^/[$pl p$s] /"
    exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done; done
for p in $pids; do wait $p || rc=1; done
for pl in $PLANNERS; do echo "RESULT $RUN ${EVALCFG}_$pl: $(for s in $SEEDS; do grep -h ^success_rate ${LW_RESROOT:-$H/results}/$RUN/${EVALCFG}_$pl/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
