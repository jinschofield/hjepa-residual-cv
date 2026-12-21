#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 8: AntMaze OOD levels (goals 6 or 9 maze cells away; no training trajectory spans more than 5 cells). One model, three planner seeds as
# three processes on one A100 (as b_ant_eval.sbatch). MODE = arm (two-level, FULL = l2o_fixed2_fd2 | l2o_fact_uni_resid_fd2) | flat (ant_hjepa_l2, flat planner).
# LEVEL = c6 | c9. Results: results/<model>/<config>_burst/p<seed>/metrics.yaml.
source /scratch/js16012/burst_reacher/jobs/common.sh
export H=$HJEPA_HOME R P; cd $R/h_jepa; SECONDS=0; rc=0; pids=""
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case ${MODE:?} in
  arm)  M=${FULL:?}; CFG=ant_l2_seg_${LEVEL:?};;
  flat) M=ant_hjepa_l2; CFG=ant_flat_${LEVEL:?};;
  *) echo "MODE must be arm or flat"; exit 9;;
esac
POLICY=$H/ckpts/ant/$M/seed42/${M}_object.ckpt; [ -f $POLICY ] || { echo "missing $POLICY"; exit 2; }
TASKS=assets/eval_trajs/ood_pieces/ant_cells${LEVEL#c}_n50.pt; [ -f $TASKS ] || { echo "missing $R/h_jepa/$TASKS"; exit 3; }
[ -f config/eval/$CFG.yaml ] || { echo "missing config/eval/$CFG.yaml"; exit 4; }
grep -q "ood_pieces/ant_cells${LEVEL#c}_n50.pt" config/eval/$CFG.yaml || { echo "config $CFG does not point at $TASKS"; exit 5; }
echo "model $M config $CFG tasks $TASKS"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for s in 42 43 44; do o=$H/results/$M/${CFG}_burst/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( $P eval.py --config-name $CFG policy=$POLICY seed=$s output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|rror|Traceback|EGL|CUDA|Killed" | sed -u "s/^/[p$s] /" | cut -c1-300; exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done
( while sleep 900; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
echo "RESULT ant $M ${CFG}_burst: $(for s in 42 43 44; do grep -h ^success_rate $H/results/$M/${CFG}_burst/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
