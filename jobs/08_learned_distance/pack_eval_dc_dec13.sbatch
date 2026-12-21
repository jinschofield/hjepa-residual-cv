#!/bin/bash
# Dec 11 copy: resubmits at most once on a bad node (job cap of 4).
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 13: planning with a learned goal distance (DISTCOST hook, baselines/distance) on an existing model, no training. Composition test:
# AntMaze beyond the 5-cell training horizon. ENV, FULL (base model), EVALCFG, KIND, HEAD; three planner seeds on ONE GPU.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) if [ -z "$RESUB" ]; then echo "bad node $(hostname -s): resubmitting once"; RESUB=1 sbatch --export=ALL,RESUB=1 --job-name=${SLURM_JOB_NAME} "$0"; else echo "bad node again: stop"; fi; exit 99;; esac
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; T=${FULL:?}_fd2; POLICY=$H/ckpts/${ENV:?}/$T/seed42/${T}_object.ckpt; export DISTCOST=${HEAD:?} DISTCOST_KIND=${KIND:?} DISTCOST_W=1 DISTCOST_POW=2 DISTCOST_LIB=${DISTCOST_LIB:-/scratch/js16012/baselines/distance_snap_dec13/burst_dist/code/heads.py}
[ -f $DISTCOST ] || { echo "no head $DISTCOST"; exit 4; }; grep -q DISTCOST $R/h_jepa/hierarchical_solver.py || { echo "solver not patched"; exit 6; }; [ -f $POLICY ] || { echo "no twin $T"; exit 5; }
tag=dc_$KIND; cd $R/h_jepa; SECONDS=0; rc=0
for w in 1; do pids=""
  for s in ${PSEEDS:-42 43 44}; do o=$H/results/$T/${EVALCFG:?}_${tag}/p$s; [ -f $o/metrics.yaml ] && { echo "done: $w p$s"; continue; }; mkdir -p $o
    ( for attempt in 1 2 3; do /scratch/js16012/envs/hjepa/bin/python eval.py --config-name $EVALCFG policy=$POLICY seed=$s output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|distance cost|distance head|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$tag$w p$s] /" | cut -c1-260; r=${PIPESTATUS[0]}; [ $r -ne 134 ] && break; done; exit $r ) & pids="$pids $!"
  done
  for p in $pids; do wait $p || rc=1; done
done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
