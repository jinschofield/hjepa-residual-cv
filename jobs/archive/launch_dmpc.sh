#!/bin/bash
# Dec 1: differentiable MPC as a fine-tune (one more epoch from the trained fixed-stride model), Cube and Push-T. The last 3 steps of the in-training search are differentiable.
#   ft_dm0.1  waypoint loss through the solver     ft_dma0.1  waypoint loss + imitation of the logged actions through the solver     ft_dmi0.1  imitation through the solver only
# Controls already trained on Nov 29: ft_ctl (no term) and ft_wp0.1 (the same waypoint loss with the plan held constant).
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass; X="--wp_every 8 --wp_states 32 --wp_inner 12 --wp_unroll 3"
for env in ${ENVS:-cube pusht}; do base=${env}_l2o_fixed2; CP=${env}_; CACHE=${env}_l1
  COMMON="--mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env --init_from $H/ckpts/$env/$base/seed42/${base}_object.ckpt --epochs 1"
  SPECS="${base}_ft_dm0.1|--wp_coeff 0.1 $X@@${base}_ft_dma0.1|--wp_coeff 0.1 --wp_act_coeff 0.1 $X@@${base}_ft_dmi0.1|--wp_coeff 0.000001 --wp_act_coeff 0.1 $X"
  for t in ft_dm0.1 ft_dma0.1 ft_dmi0.1; do [ -e $H/ckpts/$env/${base}_$t ] && { echo "STALE $env ${base}_$t"; exit 1; }; done
  J=$(sbatch --parsable --job-name=pk_${base}_dm --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep_guard.sbatch); echo "train $base $J"
  for t in ft_dm0.1 ft_dma0.1 ft_dmi0.1; do echo "eval ${base}_$t $(sbatch --parsable --dependency=afterok:$J --job-name=pm_${base}_$t --export=ALL,ENV=$env,FULL=${base}_$t,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch)"; done
done
