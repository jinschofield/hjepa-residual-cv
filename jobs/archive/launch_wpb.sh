#!/bin/bash
# Nov 29: waypoint realism term, cheaper schedule (every 8th step, 32 states, 12 inner steps), fixed stride, frozen lower level, seed 42, 4 environments, weights 0.01 / 0.03 / 0.1.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass; X="--wp_every 8 --wp_states 32 --wp_inner 12"
for env in ant fourroom cube pusht; do PRE=$([ $env = ant ] || echo ${env}_); base=${PRE}l2o_fixed2
  case $env in ant) CP=ant_; CACHE=l1;; *) CP=${env}_; CACHE=${env}_l1;; esac
  COMMON="--mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env"
  SPECS="${base}_wpb0.01|--wp_coeff 0.01 $X@@${base}_wpb0.03|--wp_coeff 0.03 $X@@${base}_wpb0.1|--wp_coeff 0.1 $X"
  for t in wpb0.01 wpb0.03 wpb0.1; do [ -e $H/ckpts/$env/${base}_$t ] && { echo "STALE $env ${base}_$t"; exit 1; }; done
  J=$(sbatch --parsable --job-name=pk_${base}_wpb --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep_guard.sbatch)
  for k in 2 3; do J=$(sbatch --parsable --dependency=afterany:$J --job-name=pk_${base}_wpb$k --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep.sbatch); done; echo "train $base ... $J"
  for t in wpb0.01 wpb0.03 wpb0.1; do full=${base}_$t
    if [ $env = fourroom ]; then d=$J; kind=afterok; for k in a b c; do d=$(sbatch --parsable --dependency=$kind:$d --job-name=pm_fr_${t}_$k --export=ALL,ENV=$env,FULLS="$full",HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval_multi.sbatch); kind=afterany; done
    else sbatch --parsable --dependency=afterok:$J --job-name=pm_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch >/dev/null; fi; done
done
