#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --requeue
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 6: AntMaze evaluation of one model, three planner seeds as three processes on one A100.
# FULL = the evaluation twin (e.g. l2o_fixed2_fd2), EVALCFG = ant_l2_seg | ant_l2_seg_d5 | ant_l2_seg_d7, TAG = result-folder suffix.
# POSCOST_W set = the planner adds the position term (read-out of BASEARM, fit_posprobe.py, fitted on training episodes).
source /scratch/js16012/burst_reacher/jobs/common.sh; H=$HJEPA_HOME; cd $R/h_jepa; SECONDS=0; rc=0; pids=""
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
POLICY=$H/ckpts/ant/${FULL:?}/seed42/${FULL}_object.ckpt; [ -f $POLICY ] || { echo "missing $POLICY"; exit 2; }
if [ -n "${POSCOST_W:-}" ]; then export POSCOST=$H/ckpts/ant/${BASEARM:?}/seed42/pos_probe.pt POSCOST_W; [ -f $POSCOST ] || { echo "missing $POSCOST"; exit 4; }; echo "position cost on: $POSCOST weight $POSCOST_W"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for s in 42 43 44; do o=$H/results/$FULL/${EVALCFG:?}_${TAG:?}/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( $P eval.py --config-name $EVALCFG policy=$POLICY seed=$s output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|position cost|rror|Traceback|EGL|CUDA|Killed" | sed -u "s/^/[p$s] /" | cut -c1-300; exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done
( while sleep 900; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
echo "RESULT ant $FULL ${EVALCFG}_$TAG: $(for s in 42 43 44; do grep -h ^success_rate $H/results/$FULL/${EVALCFG}_$TAG/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
