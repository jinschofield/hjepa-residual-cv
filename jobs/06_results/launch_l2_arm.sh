#!/bin/bash
# launch_l2_arm.sh ENV NAME "MODE ARGS" [TRAIN_SEED=42] [NCHUNKS=6]   (Nov 20) Level-2 arm on the frozen authors' level 1: chained 3:59 training
# chunks (train_l3 resumes from resume.pt; chunks after DONE exit at once), then the held-2 twin evaluated at planner seeds 42/43/44.
ENV=$1; NAME=$2; MODE=$3; TS=${4:-42}; N=${5:-6}; NICE=${NICE:-0}; DEP0=${DEP0:-}; H=/scratch/js16012/hjepa_home; R=/scratch/js16012/H-JEPA_official; LOG=/scratch/js16012/tmp/reach/launched_l2.txt
case $ENV in ant) PRE=ant_; CACHE=l1;; pusht) PRE=pusht_; CACHE=pusht_l1;; cube) PRE=cube_; CACHE=cube_l1;; fourroom) PRE=fourroom_; CACHE=fourroom_l1;; esac
FULL=$NAME$( [ $TS = 42 ] || echo _ts$TS )
ARGS="$MODE --level 2 --config ${PRE}hjepa_l2_seg --pretrained $H/ckpts/$ENV/${PRE}hjepa_l2/seed42/${PRE}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$ENV"
[ -f $H/ckpts/$ENV/$FULL/seed42/DONE ] && { echo "trained: $FULL"; DEP=""; } || {
  DEP=${DEP0:+--dependency=afterany:$DEP0}; for i in $(seq 1 $N); do J=$(sbatch --parsable --nice=$NICE $DEP --job-name=$FULL --export=ALL,ENVDIR=$ENV,NAME=$FULL,SEED=42,TRAIN_SEED=$TS,ARGS="$ARGS" $R/scripts/slurm_nyu/l3_train.sbatch); DEP="--dependency=afterany:$J"; done
  echo "train $ENV $FULL ($MODE) seed $TS chunks $N last job $J $(date)" | tee -a $LOG; DEP="--dependency=afterok:$J"; }
HELD=${HELD:-2}; TWIN=${FULL}_fd${HELD}; for PS in 42 43 44; do OUT=$H/results/$TWIN/${ENV}_l2_seg/p$PS; [ -f $OUT/metrics.yaml ] && continue; mkdir -p $OUT
  J=$(sbatch --parsable --nice=$NICE $DEP --job-name=ev_${TWIN}_${ENV}_l2_seg_p$PS --export=ALL,TWIN_SRC=$FULL,HELD=$HELD,ENV=$ENV,POLICY=$H/ckpts/$ENV/$TWIN/seed42/${TWIN}_object.ckpt,EVALCFG=${ENV}_l2_seg,OUTDIR=$OUT,SEED=$PS,EVAL_SCRIPT=hjepa_eval $R/scripts/slurm_nyu/eval_with_twin.sbatch)
  echo "eval $TWIN p$PS job $J" | tee -a $LOG; done
