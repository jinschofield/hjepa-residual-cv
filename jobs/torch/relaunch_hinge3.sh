#!/bin/bash
# Nov 27: the adaptive-loss training runs at about 72 ms per step, about 7 hours for 5 epochs, so two 3:59 jobs may not be enough.
# Add a third continuation behind each and move the evaluations to wait on it.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass
declare -A J2=([ant]=24882321 [fourroom]=24882326 [cube]=24882329 [pusht]=24882345)
for env in ant fourroom cube pusht; do PRE=$([ $env = ant ] || echo ${env}_); base=${PRE}l2o_fixed2
  case $env in ant) CP=ant_; CACHE=l1;; *) CP=${env}_; CACHE=${env}_l1;; esac
  COMMON="--mode fixed --stride 2 --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env"
  SPECS="${base}_hAll|--hinge 1 --reg_decay 0.1 --emp_coeff 0.1 --inert_coeff 0.1 --overlap_coeff 0.1@@${base}_hO|--hinge 1 --reg_decay 0.1 --overlap_coeff 0.1@@${base}_hRB|--hinge 1 --reg_decay 0.1 --emp_coeff 0.1"
  J3=$(sbatch --parsable --dependency=afterany:${J2[$env]} --job-name=pk_${base}_hinge3 --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep.sbatch); echo "third $base $J3"
  if [ $env = fourroom ]; then scancel -u js16012 -n pm_fourroom_hinge_all; sbatch --parsable --dependency=afterok:$J3 --job-name=pm_fourroom_hinge_all --export=ALL,ENV=$env,FULLS="${base}_hAll ${base}_hO ${base}_hRB",HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval_multi.sbatch
  else for t in hAll hO hRB; do full=${base}_$t; scancel -u js16012 -n pm_$full; sbatch --parsable --dependency=afterok:$J3 --job-name=pm_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch; done; fi
done
