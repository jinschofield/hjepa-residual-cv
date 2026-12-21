#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
#SBATCH --time=10:00:00
# Dec 6: evaluation with a result-folder tag (RTAG) and an optional joint tolerance (REACHER_QPOS_TOL, from the environment; default 0.05).
# MODE=flat (lower level alone) | plain (base two-level model) | arm (top level FULL) | lewm (single-level model FULL, planned flat). Finished seeds are skipped.
source /scratch/js16012/burst_reacher/jobs/common.sh; source $K/jobs/gl.sh; E=reacher; H=$HJEPA_HOME; cd $R/h_jepa; SECONDS=0; rc=0; echo "tolerance ${REACHER_QPOS_TOL:-0.05 default} tag ${RTAG:-none}"
BASE=$H/ckpts/$E/${E}_hjepa_l2/seed42/${E}_hjepa_l2_object.ckpt
case ${MODE:?} in
  flat) POLICY=$BASE; CFG=${E}_flat; T=${E}_hjepa_l2;;
  plain) POLICY=$BASE; CFG=${E}_l2; T=${E}_hjepa_l2;;
  lewm) POLICY=$H/ckpts/$E/${FULL:?}/seed42/${FULL}_object.ckpt; CFG=${E}_flat; T=$FULL; [ -f $H/ckpts/$E/$FULL/seed42/DONE ] || { echo "model $FULL is not trained"; exit 3; };;
  arm) T=${FULL:?}_fd2; POLICY=$H/ckpts/$E/$T/seed42/${T}_object.ckpt; CFG=${E}_l2_seg
       [ -f $H/ckpts/$E/$FULL/seed42/DONE ] || { echo "model $FULL is not trained"; exit 3; }
       [ -f $POLICY ] || CUDA_VISIBLE_DEVICES= CKPT_SEED=42 HJEPA_CKPT_ENV=$E $P make_forced_dur.py $FULL $T 2 2>&1 | tail -2;;
esac
[ -f $POLICY ] || { echo "policy missing: $POLICY"; exit 2; }
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
for off in ${OFFSETS:-25 50 100}; do pids=""; OV="load_eval_trajs_path=assets/eval_trajs/$E/goal_offset_${off}_val.pt eval.goal_offset_steps=$off eval.eval_budget=$((2*off))"
  for s in 42 43 44; do o=$H/results/$T/${CFG}${RTAG:-}_o$off/p$s; [ -f $o/metrics.yaml ] && { echo "done: o$off p$s"; continue; }; mkdir -p $o
    ( $P eval.py --config-name $CFG policy=$POLICY seed=$s output.dir=$o $OV 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[o$off p$s] /"; exit ${PIPESTATUS[0]} ) & pids="$pids $!"; done
  for p in $pids; do wait $p || rc=1; done
  echo "RESULT $T ${CFG}${RTAG:-}_o$off: $(for s in 42 43 44; do grep -h ^success_rate $H/results/$T/${CFG}${RTAG:-}_o$off/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
done; kill $mon 2>/dev/null; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
