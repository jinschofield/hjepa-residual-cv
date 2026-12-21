#!/bin/bash
# Nov 27: the three properties optimised directly, on H-JEPA's fixed stride with the frozen lower level, training seed 42, 4 environments.
#   _dAll  read-back (empowerment) loss 0.1 + invented-move penalty 0.1 + overlap penalty 0.1
#   _dO    overlap penalty 0.1 alone
#   _dOE   read-back loss 0.1 + overlap penalty 0.1
# Three variants per GPU; a 40-step guard first; a continuation job behind each training job for the 3:59 limit; evaluations after that.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass
for env in ant fourroom cube pusht; do PRE=$([ $env = ant ] || echo ${env}_); base=${PRE}l2o_fixed2
  case $env in ant) CP=ant_; CACHE=l1;; *) CP=${env}_; CACHE=${env}_l1;; esac
  COMMON="--mode fixed --stride 2 --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env"
  SPECS="${base}_hAll|--hinge 1 --reg_decay 0.1 --emp_coeff 0.1 --inert_coeff 0.1 --overlap_coeff 0.1@@${base}_hO|--hinge 1 --reg_decay 0.1 --overlap_coeff 0.1@@${base}_hRB|--hinge 1 --reg_decay 0.1 --emp_coeff 0.1"
  J=$(sbatch --parsable --job-name=pk_${base}_hinge --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep_guard.sbatch)
  J2=$(sbatch --parsable --dependency=afterany:$J --job-name=pk_${base}_hinge2 --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep.sbatch); echo "train ${base} $J then $J2"
  if [ $env = fourroom ]; then E=$(sbatch --parsable --dependency=afterok:$J2 --job-name=pm_fourroom_hinge_all --export=ALL,ENV=$env,FULLS="${base}_hAll ${base}_hO ${base}_hRB",HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval_multi.sbatch); echo "eval fourroom all $E"
  else for t in hAll hO hRB; do full=${base}_$t; E=$(sbatch --parsable --dependency=afterok:$J2 --job-name=pm_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch); echo "eval $full $E"; done; fi
done
