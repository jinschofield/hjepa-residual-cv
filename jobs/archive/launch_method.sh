#!/bin/bash
# Nov 27: the losses as a method, on H-JEPA's fixed stride with the authors' frozen lower level, one training seed, 4 environments.
#   _mEI  empowerment term 0.1, weighted by the rule (off at an action-alone share of 0.036) + invented-move penalty 0.1
#   _mI   invented-move penalty 0.1 only
#   _mEuI empowerment term 0.1 with a constant weight + invented-move penalty 0.1
# Three variants per GPU; each training job starts with a 40-step guard. Evaluations: 3 planner seeds per GPU, after training.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass
for env in ant fourroom cube pusht; do PRE=$([ $env = ant ] || echo ${env}_); base=${PRE}l2o_fixed2
  case $env in ant) CP=ant_; CACHE=l1;; *) CP=${env}_; CACHE=${env}_l1;; esac
  COMMON="--mode fixed --stride 2 --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env"
  SPECS="${base}_mEI|--emp_coeff 0.1 --emp_rule_share 0.036 --inert_coeff 0.1@@${base}_mI|--inert_coeff 0.1@@${base}_mEuI|--emp_coeff 0.1 --inert_coeff 0.1"
  J=$(sbatch --parsable --job-name=pk_${base}_method --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep_guard.sbatch); echo "train ${base}_method $J"
  for t in mEI mI mEuI; do full=${base}_$t; E=$(sbatch --parsable --dependency=afterok:$J --job-name=pm_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch); echo "eval $full $E"; done
done
