#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 6: a single-level lower level (LeWM) of any environment, ordinary or residual (EXTRA), EPOCHS epochs (default 4), batch 64.
# ENVDIR (checkpoint folder), CONFIG (<env>_lewm), NAME. Resumable; then the lower level alone is evaluated with FLATCFG (3 planner seeds).
source /scratch/js16012/burst_reacher/jobs/common.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
H=$HJEPA_HOME; D=$H/ckpts/${ENVDIR:?}/${NAME:?}/seed42; cd $R/h_jepa; SECONDS=0
if [ ! -f $D/DONE ]; then
  stage "training $NAME ($CONFIG, ${EPOCHS:-4} epochs) on $(cat /proc/sys/kernel/hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  $P main_hjepa.py --config-name ${CONFIG:?} output_model_name=$NAME trainer.max_epochs=${EPOCHS:-4} loader.batch_size=64 ${EXTRA:-} seed=42 planning_eval.enabled=false final_probing_decoding_eval.enabled=false 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -v "^\s*$" | tr '\r' '\n' | grep --line-buffered -E "Epoch [0-9]+/[0-9]+ .*(000|999)/|rror|Trace|Killed|saved|rc=" | cut -c1-220
  rc=${PIPESTATUS[0]}; echo "train rc=$rc elapsed=${SECONDS}s"
  [ $rc -eq 0 ] && ls $D/*_object.ckpt >/dev/null 2>&1 && echo "$(date) rc=0" > $D/DONE
  [ -f $D/DONE ] || exit 1
fi
stage "lower level alone: $FLATCFG"; rc=0; pids=""
for s in 42 43 44; do o=$H/results/$NAME/${FLATCFG:?}/p$s; [ -f $o/metrics.yaml ] && continue; mkdir -p $o
  ( $P eval.py --config-name $FLATCFG policy=$D/${NAME}_object.ckpt seed=$s output.dir=$o 2>&1 | grep --line-buffered -E "success_rate|rror|Traceback" | sed -u "s/^/[p$s] /" | cut -c1-260; exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done
for p in $pids; do wait $p || rc=1; done
echo "RESULT $NAME $FLATCFG: $(for s in 42 43 44; do grep -h ^success_rate $H/results/$NAME/$FLATCFG/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
