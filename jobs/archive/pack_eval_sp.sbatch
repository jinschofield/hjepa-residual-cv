#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 29: planning with the skill prior on an existing model, no training.  ENV, FULL (base model), EVALCFG, WEIGHTS; three planner seeds per weight as three processes on ONE GPU, weights one after another.
# UNCOND=1: the control prior that ignores the state (output tag spu).  TOL: tolerance of the hinge (default 1.0).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): resubmitting"; sbatch --job-name=${SLURM_JOB_NAME} "$0" >/dev/null 2>&1; exit 99;; esac
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; T=${FULL:?}_fd2; POLICY=$H/ckpts/${ENV:?}/$T/seed42/${T}_object.ckpt; export SKILLPRIOR=$H/ckpts/$ENV/$FULL/seed42/skill_prior.pt
[ -f $SKILLPRIOR ] || { echo "no skill prior for $FULL"; exit 4; }; [ -f $POLICY ] || { echo "no twin $T"; exit 5; }
tag=sp; [ -n "${UNCOND:-}" ] && { export SKILLPRIOR_UNCOND=1; tag=spu; }; [ -n "${TOL:-}" ] && { export SKILLPRIOR_TOL=$TOL; tag=${tag}t$TOL; }
cd $R/h_jepa; SECONDS=0; rc=0
for w in ${WEIGHTS:?}; do pids=""
  for s in ${PSEEDS:-42 43 44}; do o=$H/results/$T/${EVALCFG:?}_${tag}$w/p$s; [ -f $o/metrics.yaml ] && { echo "done: $w p$s"; continue; }; mkdir -p $o
    ( for attempt in 1 2 3; do SKILLPRIOR_W=$w /scratch/js16012/envs/hjepa/bin/python eval.py --config-name $EVALCFG policy=$POLICY seed=$s output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|skill prior|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$tag$w p$s] /" | cut -c1-260; r=${PIPESTATUS[0]}; [ $r -ne 134 ] && break; done; exit $r ) & pids="$pids $!"
  done
  for p in $pids; do wait $p || rc=1; done
done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
