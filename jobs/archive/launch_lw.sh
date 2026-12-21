#!/bin/bash
# Nov 30: the freezing control. A fixed-stride top level trained once on a lower level that was trained alone (LeWM), 3 training seeds on one GPU,
# AntMaze and Push-T; a continuation behind each for the 3:59 limit; then the evaluations (3 planner seeds per GPU per model).
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass
for env in ant pusht; do CP=${env}_; PRE=$([ $env = ant ] || echo ${env}_); base=${PRE}l2o_fixed2_lw
  ARGS="--mode fixed --stride 2 --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}lewm/seed42/${CP}lewm_object.ckpt --cache $H/l3cache/${CP}lewm_l1_train.pt --val_cache $H/l3cache/${CP}lewm_l1_val.pt --out_root $H/ckpts/$env"
  J=$(sbatch --parsable --job-name=pk_${base} --export=ALL,ENVDIR=$env,BASE=$base,ARGS="$ARGS" $B/pack_train.sbatch)
  J2=$(sbatch --parsable --dependency=afterany:$J --job-name=pk_${base}_c --export=ALL,ENVDIR=$env,BASE=$base,ARGS="$ARGS" $B/pack_train.sbatch); echo "train $base $J then $J2"
  for ts in "" _ts43 _ts44; do full=$base$ts; E=$(sbatch --parsable --dependency=afterok:$J2 --job-name=pm_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch); echo "eval $full $E"; done
done
