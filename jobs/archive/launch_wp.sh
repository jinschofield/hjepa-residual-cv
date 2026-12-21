#!/bin/bash
# Nov 29: read-back on REAL pairs with gradient into the action code, fixed stride, frozen lower level, training seed 42, 4 environments, weights 0.03 / 0.1 / 0.3.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass
for env in ant fourroom cube pusht; do PRE=$([ $env = ant ] || echo ${env}_); base=${PRE}l2o_fixed2
  case $env in ant) CP=ant_; CACHE=l1;; *) CP=${env}_; CACHE=${env}_l1;; esac
  COMMON="--mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env"
  SPECS="${base}_wp0.01|--wp_coeff 0.01@@${base}_wp0.03|--wp_coeff 0.03@@${base}_wp0.1|--wp_coeff 0.1"
  for t in wp0.01 wp0.03 wp0.1; do [ -e $H/ckpts/$env/${base}_$t ] && { echo "STALE $env ${base}_$t"; exit 1; }; done
  J=$(sbatch --parsable --job-name=pk_${base}_wp --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep_guard.sbatch)
  J2=$(sbatch --parsable --dependency=afterany:$J --job-name=pk_${base}_wp2 --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep.sbatch); J2=$(sbatch --parsable --dependency=afterany:$J2 --job-name=pk_${base}_wp3 --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep.sbatch); echo "train ${base} $J then ... $J2"
  if [ $env = fourroom ]; then E1=$(sbatch --parsable --dependency=afterok:$J2 --job-name=pm_fourroom_wp_1 --export=ALL,ENV=$env,FULLS="${base}_wp0.01 ${base}_wp0.03 ${base}_wp0.1",HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval_multi.sbatch)
    for k in 2 3; do E1=$(sbatch --parsable --dependency=afterany:$E1 --job-name=pm_fourroom_wp_$k --export=ALL,ENV=$env,FULLS="${base}_wp0.01 ${base}_wp0.03 ${base}_wp0.1",HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval_multi.sbatch); done; echo "eval fourroom chain ends $E1"
  else for t in wp0.01 wp0.03 wp0.1; do full=${base}_$t; E=$(sbatch --parsable --dependency=afterok:$J2 --job-name=pm_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch); echo "eval $full $E"; done; fi
done
