#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/tmp/bl22/acid/logs/%x_%j.out
# Dec 22: ACID baseline, packed evaluation: the three planner seeds of the PLAIN model as three processes on ONE GPU, with the ACID cost at level 2.
# Copy of bypass/svreg/pack_eval_tag.sbatch with the ACID switches set here and the ACID lines kept in the log.  ENV, FULL, HELD, EVALCFG, TAG, PSEEDS.
# Idempotent: a seed with metrics.yaml is skipped; the chunked evaluation resumes from its completed tasks after a requeue.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): resubmitting"; sbatch --job-name=${SLURM_JOB_NAME} /scratch/js16012/tmp/bl22/acid/eval.sbatch | tee -a /scratch/js16012/tmp/bl22/acid/jobs.txt; exit 99;; esac
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; T=${FULL:?}_fd${HELD:-2}; POLICY=$H/ckpts/${ENV:?}/$T/seed42/${T}_object.ckpt
export ACID_IDM=$H/ckpts/$ENV/$FULL/seed42/acid_idm.pt ACID_LAMBDA=${ACID_LAMBDA:-0.07} ACID_LEVEL=2
[ -f $ACID_IDM ] || { echo "no inverse model for $FULL"; exit 4; }
[ -f $POLICY ] || { echo "twin missing"; exit 2; }
case ${TAG:?} in *_acid) ;; *) echo "TAG must end in _acid (never the plain folder)"; exit 8;; esac
cd $R/h_jepa; SECONDS=0; pids=""
for s in ${PSEEDS:-42 43 44}; do o=$H/results/$T/$TAG/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( for attempt in 1 2 3; do /scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:?} policy=$POLICY seed=$s output.dir=$o ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "ACID|success_rate|rror|Traceback|metrics|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[p$s] /"; rc=${PIPESTATUS[0]}; [ $rc -ne 134 ] && break; done; exit $rc ) & pids="$pids $!"
done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for s in ${PSEEDS:-42 43 44}; do [ -f $H/results/$T/$TAG/p$s/metrics.yaml ] || rc=1; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
