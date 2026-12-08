#!/bin/bash
# Nov 29: fine-tune test of the waypoint term on Torch. Start from the trained fixed-stride model, one more epoch: control (no term), waypoint 0.03, waypoint 0.1. Cube and Push-T first.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass; X="--wp_every 8 --wp_states 32 --wp_inner 12"
for env in ${ENVS:-cube pusht}; do PRE=$([ $env = ant ] || echo ${env}_); base=${PRE}l2o_fixed2
  case $env in ant) CP=ant_; CACHE=l1;; *) CP=${env}_; CACHE=${env}_l1;; esac
  COMMON="--mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env --init_from $H/ckpts/$env/$base/seed42/${base}_object.ckpt --epochs 1"
  SPECS="${base}_ft_wp0.03|--wp_coeff 0.03 $X@@${base}_ft_ctl|@@${base}_ft_wp0.1|--wp_coeff 0.1 $X"
  for t in ft_ctl ft_wp0.03 ft_wp0.1; do [ -e $H/ckpts/$env/${base}_$t ] && { echo "STALE $env ${base}_$t"; exit 1; }; done
  J=$(sbatch --parsable --job-name=pk_${base}_ft --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep_guard.sbatch); echo "train $base $J"
  for t in ft_ctl ft_wp0.03 ft_wp0.1; do sbatch --parsable --dependency=afterok:$J --job-name=pm_${base}_$t --export=ALL,ENV=$env,FULL=${base}_$t,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch >/dev/null; done
done
