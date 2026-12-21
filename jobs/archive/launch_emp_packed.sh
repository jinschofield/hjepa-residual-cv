#!/bin/bash
# Nov 25: the empowerment-term arms resubmitted as packed jobs: one GPU trains the three seeds of an arm, one GPU evaluates the three
# planner seeds of a model.  AntMaze, FourRoom and Cube.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass; U="--mode random --d_min 1 --d_max 3 --hist 1:0.34;2:0.33;3:0.33"
for env in ant fourroom cube; do case $env in ant) PRE=; CP=ant_; CACHE=l1;; *) PRE=${env}_; CP=${env}_; CACHE=${env}_l1;; esac
  COMMON="$U --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env"
  for spec in "rand_uni_emp|--emp_coeff 0.5" "fact_uni_resid_emp|--factored_lambda 0 --factored_mode resid --emp_coeff 0.5"; do base=${PRE}l2o_${spec%%|*}; extra=${spec##*|}
    J=$(sbatch --parsable --job-name=pk_$base --export=ALL,ENVDIR=$env,BASE=$base,ARGS="$COMMON $extra" $B/pack_train.sbatch); echo "packtrain $base $J"
    for ts in 42 43 44; do full=$base$([ $ts = 42 ] || echo _ts$ts); E=$(sbatch --parsable --dependency=afterok:$J --job-name=pe_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch); echo "packeval $full $E"; done
  done
done
