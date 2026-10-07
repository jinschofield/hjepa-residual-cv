#!/bin/bash
# launch_ant.sh NAME CONFIG "OVERRIDES" "EVALCFG1 EVALCFG2 ..." [NCHUNKS] [SEED]
# Chains NCHUNKS resumable 3:59 training chunks of the official trainer, then 3 planner-seed evaluations per eval config.
NAME=$1; CONFIG=$2; OV=$3; EVALS=$4; N=${5:-6}; SEED=${6:-42}
cd /scratch/js16012/H-JEPA_official; LOG=/scratch/js16012/tmp/antmaze_jobs.txt; H=/scratch/js16012/hjepa_home
echo "== official $NAME ($CONFIG; $OV) $(date)" | tee -a $LOG
DEP=""
for i in $(seq 1 $N); do
  J=$(sbatch --parsable $DEP --job-name=${NAME} --export=ALL,CONFIG=$CONFIG,NAME=$NAME,SEED=$SEED,OVERRIDES="$OV" scripts/slurm_nyu/hjepa_train.sbatch)
  echo "$NAME chunk $i job $J" | tee -a $LOG; DEP="--dependency=afterany:$J"
done
LAST=$J
for E in $EVALS; do for PS in 42 43 44; do
  J=$(sbatch --parsable --dependency=afterok:$LAST --job-name=ev_${NAME}_${E}_p${PS} --export=ALL,POLICY=$H/ckpts/ant/$NAME/seed$SEED/${NAME}_object.ckpt,EVALCFG=$E,OUTDIR=$H/results/$NAME/$E/p$PS,SEED=$PS scripts/slurm_nyu/hjepa_eval.sbatch)
  echo "eval $NAME $E planner $PS job $J" | tee -a $LOG
done; done
