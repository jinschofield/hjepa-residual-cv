#!/bin/bash
# Nov 25: completes the empowerment-term weight sweep (0.02 / 0.1 / 0.5, one training seed, three weights per GPU):
#  (a) H-JEPA's own design, the fixed stride of two, in four environments;  (b) the variable-length arms in Push-T, which the first sweep left out.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass; U="--mode random --d_min 1 --d_max 3 --hist 1:0.34;2:0.33;3:0.33"
go() { env=$1; base=$2; mode=$3; extra=$4; case $env in ant) CP=ant_; CACHE=l1;; *) CP=${env}_; CACHE=${env}_l1;; esac
  COMMON="$mode --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env"
  SPECS="${base}_e002|$extra --emp_coeff 0.02@@${base}_e01|$extra --emp_coeff 0.1@@${base}_e05|$extra --emp_coeff 0.5"
  J=$(sbatch --parsable --job-name=pk_${base}_esweep --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep.sbatch); echo "packtrain ${base}_esweep $J"
  for t in e002 e01 e05; do full=${base}_$t; E=$(sbatch --parsable --dependency=afterok:$J --job-name=pe_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch); echo "packeval $full $E"; done; }
for env in ant fourroom cube pusht; do PRE=$([ $env = ant ] || echo ${env}_); go $env ${PRE}l2o_fixed2 "--mode fixed --stride 2" ""; done
go pusht pusht_l2o_rand_uni "$U" ""; go pusht pusht_l2o_fact_uni_resid "$U" "--factored_lambda 0 --factored_mode resid"
