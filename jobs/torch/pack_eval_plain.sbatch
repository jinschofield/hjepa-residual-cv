#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 26: the AUTHORS' own two-level model, untouched, three processes on ONE GPU.  ENV, EVALCFG, and either PSEEDS (plain planner, one
# process per planner seed) or WEIGHTS (the planner's off-chart cost at planner seed 42, one process per weight).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): resubmitting"; sbatch --job-name=${SLURM_JOB_NAME} "$0" >/dev/null 2>&1; exit 99;; esac
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; N=${ENV:?}_hjepa_l2; POLICY=$H/ckpts/$ENV/$N/seed42/${N}_object.ckpt; cd $R/h_jepa; SECONDS=0; pids=""; outs=""
run() { o=$1; s=$2; shift 2; [ -f $o/metrics.yaml ] && { echo "done: $o"; return; }; mkdir -p $o
  ( for attempt in 1 2 3; do env "$@" /scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:?} policy=$POLICY seed=$s output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|off-chart|rror|Traceback|metrics|[Aa]bort|Killed|CUDA|EGL" | sed -u "s|^|[$(basename $(dirname $o))/$(basename $o)] |"; rc=${PIPESTATUS[0]}; [ $rc -ne 134 ] && break; done; exit $rc ) & pids="$pids $!"; }
for s in ${PSEEDS:-}; do o=$H/results/$N/$EVALCFG/p$s; outs="$outs $o"; run $o $s X=1; done
for w in ${WEIGHTS:-}; do o=$H/results/$N/${EVALCFG}_oc$w/p42; outs="$outs $o"; run $o 42 OFFCHART_IDM=$H/ckpts/$ENV/$N/seed42/offchart_idm.pt OFFCHART_W=$w OFFCHART_LEVEL=2; done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for o in $outs; do [ -f $o/metrics.yaml ] || rc=1; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
