#!/bin/bash
# Nov 25: empowerment-term weight sweep, 0.02 / 0.1 / 0.5, one training seed, alone and with predicting the change, AntMaze / FourRoom / Cube.
# The three weights of an arm train on one GPU; each model's three planner seeds evaluate on one GPU.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass; U="--mode random --d_min 1 --d_max 3 --hist 1:0.34;2:0.33;3:0.33"
for env in ant fourroom cube; do case $env in ant) PRE=; CP=ant_; CACHE=l1;; *) PRE=${env}_; CP=${env}_; CACHE=${env}_l1;; esac
  COMMON="$U --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env"
  for spec in "rand_uni|" "fact_uni_resid|--factored_lambda 0 --factored_mode resid"; do base=${PRE}l2o_${spec%%|*}; extra=${spec##*|}
    SPECS="${base}_e002|$extra --emp_coeff 0.02@@${base}_e01|$extra --emp_coeff 0.1@@${base}_e05|$extra --emp_coeff 0.5"
    J=$(sbatch --parsable --job-name=pk_${base}_esweep --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep.sbatch); echo "packtrain ${base}_esweep $J"
    for t in e002 e01 e05; do full=${base}_$t; E=$(sbatch --parsable --dependency=afterok:$J --job-name=pe_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch); echo "packeval $full $E"; done
  done
done
