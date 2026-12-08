#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Packed off-chart-cost sweep (Nov 25): one model, several weights of the planner's off-chart cost as parallel processes on ONE GPU.
# ENV, FULL (model name), HELD, EVALCFG, WEIGHTS (e.g. "0.1 1 10"), PSEED.  Results in results/<twin>/<EVALCFG>_oc<w>/p<seed>.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): resubmitting"; sbatch --job-name=${SLURM_JOB_NAME} "$0" >/dev/null 2>&1; exit 99;; esac
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; T=${FULL:?}_fd${HELD:-2}; POLICY=$H/ckpts/${ENV:?}/$T/seed42/${T}_object.ckpt; export OFFCHART_IDM=$H/ckpts/$ENV/$FULL/seed42/offchart_idm.pt
[ -f $OFFCHART_IDM ] || { echo "no inverse model for $FULL"; exit 4; }
[ -f $POLICY ] || CUDA_VISIBLE_DEVICES= CKPT_SEED=42 HJEPA_CKPT_ENV=$ENV /scratch/js16012/envs/hjepa/bin/python $R/h_jepa/make_forced_dur.py $FULL $T ${HELD:-2}
[ -f $POLICY ] || { echo "twin missing"; exit 2; }
cd $R/h_jepa; SECONDS=0; pids=""; s=${PSEED:-42}
for w in ${WEIGHTS:?}; do o=$H/results/$T/${EVALCFG:?}_oc$w/p$s; [ -f $o/metrics.yaml ] && { echo "done: w$w"; continue; }; mkdir -p $o
  ( for attempt in 1 2 3; do OFFCHART_W=$w /scratch/js16012/envs/hjepa/bin/python eval.py --config-name $EVALCFG policy=$POLICY seed=$s output.dir=$o ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|off-chart|rror|Traceback|metrics|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[w$w] /"; rc=${PIPESTATUS[0]}; [ $rc -ne 134 ] && break; done; exit $rc ) & pids="$pids $!"
done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for w in $WEIGHTS; do [ -f $H/results/$T/${EVALCFG}_oc$w/p$s/metrics.yaml ] || rc=1; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
