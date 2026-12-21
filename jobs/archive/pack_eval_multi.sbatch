#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Packed evaluation (Nov 25): the three planner seeds of one model as three processes on ONE GPU.  ENV, FULL (model name), HELD, EVALCFG, PSEEDS.
# Idempotent: a seed with metrics.yaml is skipped; the chunked evaluation resumes from its completed tasks after a requeue.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): resubmitting"; sbatch --job-name=${SLURM_JOB_NAME} "$0" >/dev/null 2>&1; exit 99;; esac
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; cd $R/h_jepa; SECONDS=0; pids=""
# Nov 27: several models' evaluations on ONE GPU (FULLS = model names), 3 planner seeds each, for environments whose evaluation is CPU-bound.
for FULL in ${FULLS:?}; do T=${FULL}_fd${HELD:-2}; POLICY=$H/ckpts/${ENV:?}/$T/seed42/${T}_object.ckpt
  [ -f $H/ckpts/$ENV/$FULL/seed42/DONE ] || { echo "model $FULL is not trained"; continue; }
  [ -f $POLICY ] || CUDA_VISIBLE_DEVICES= CKPT_SEED=42 HJEPA_CKPT_ENV=$ENV /scratch/js16012/envs/hjepa/bin/python $R/h_jepa/make_forced_dur.py $FULL $T ${HELD:-2}
  [ -f $POLICY ] || { echo "twin missing for $FULL"; continue; }
  for s in ${PSEEDS:-42 43 44}; do o=$H/results/$T/${EVALCFG:?}/p$s; [ -f $o/metrics.yaml ] && { echo "done: $FULL p$s"; continue; }; mkdir -p $o
    ( for attempt in 1 2 3; do /scratch/js16012/envs/hjepa/bin/python eval.py --config-name $EVALCFG policy=$POLICY seed=$s output.dir=$o ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|rror|Traceback|metrics|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$FULL p$s] /"; rc=${PIPESTATUS[0]}; [ $rc -ne 134 ] && break; done; exit $rc ) & pids="$pids $!"
  done
done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for FULL in $FULLS; do for s in ${PSEEDS:-42 43 44}; do [ -f $H/results/${FULL}_fd${HELD:-2}/$EVALCFG/p$s/metrics.yaml ] || rc=1; done; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
