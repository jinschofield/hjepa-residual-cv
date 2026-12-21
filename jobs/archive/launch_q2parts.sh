#!/bin/bash
# launch_cpu_eval_wp.sh with --nice (same job file, same sharding).  usage: launch_q2parts.sh FULL TAG PARTS DEP_JOB
FULL=$1; TAG=$2; PARTS=$3; DEP=$4; B=/scratch/js16012/tmp/bypass; K=10; Q=/scratch/js16012/hjepa_home/ckpts/fourroom/$FULL/seed42/len2_queue.pt
[ -f $Q ] || { echo "no $Q"; exit 2; }
X=ALL,ENV=fourroom,FULL=$FULL,HELD=2,EVALCFG=fourroom_l2_seg,TAG=$TAG,OVERRIDES=,QUEUE_OVERRIDE=$Q,QUEUE_OVERRIDE_PARTS=$PARTS
A=$(sbatch --parsable --nice=300 --dependency=afterok:$DEP --array=0-$((K-1)) --job-name=ce_${FULL}_$TAG --export=$X,SHARDS=$K $B/cpu_eval_wp.sbatch)
F=$(sbatch --parsable --nice=300 --dependency=afterany:$A --job-name=cf_${FULL}_$TAG --export=$X $B/cpu_eval_wp.sbatch); echo "$FULL $TAG: array $A, finish $F"
