#!/bin/bash
# usage: launch_cpu_eval.sh ENV FULL EVALCFG TAG "OVERRIDES" [extra --export pairs, comma separated] [dependency job]
ENV=$1; FULL=$2; CFG=$3; TAG=$4; OV=$5; EXTRA=${6:+,$6}; DEP=${7:+--dependency=afterok:$7}; B=/scratch/js16012/tmp/bypass; K=${SHARDS:-10}
A=$(sbatch --parsable $DEP --array=0-$((K-1)) --job-name=ce_${FULL}_$TAG --export=ALL,ENV=$ENV,FULL=$FULL,HELD=2,EVALCFG=$CFG,TAG=$TAG,SHARDS=$K,OVERRIDES="$OV"$EXTRA $B/cpu_eval_wp.sbatch)
F=$(sbatch --parsable --dependency=afterany:$A --job-name=cf_${FULL}_$TAG --export=ALL,ENV=$ENV,FULL=$FULL,HELD=2,EVALCFG=$CFG,TAG=$TAG,OVERRIDES="$OV"$EXTRA $B/cpu_eval_wp.sbatch); echo "$FULL $TAG: array $A, finish $F"
