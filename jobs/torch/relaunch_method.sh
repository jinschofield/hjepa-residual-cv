#!/bin/bash
# Nov 27: the method training jobs for AntMaze, Cube and Push-T will hit the 3:59 limit before epoch 5. Queue a continuation behind each
# (train_l3 resumes from resume.pt and skips variants with a DONE file), and move the evaluations to wait on the continuation.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass
declare -A OLD=([ant]=24808589 [cube]=24808597 [pusht]=24808601)
for env in ant cube pusht; do PRE=$([ $env = ant ] || echo ${env}_); base=${PRE}l2o_fixed2
  case $env in ant) CP=ant_; CACHE=l1;; *) CP=${env}_; CACHE=${env}_l1;; esac
  COMMON="--mode fixed --stride 2 --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env"
  SPECS="${base}_mEI|--emp_coeff 0.1 --emp_rule_share 0.036 --inert_coeff 0.1@@${base}_mI|--inert_coeff 0.1@@${base}_mEuI|--emp_coeff 0.1 --inert_coeff 0.1"
  J=$(sbatch --parsable --dependency=afterany:${OLD[$env]} --job-name=pk_${base}_method2 --export=ALL,ENVDIR=$env,COMMON="$COMMON",SPECS="$SPECS" $B/pack_sweep.sbatch); echo "continue ${base} $J"
  for t in mEI mI mEuI; do full=${base}_$t; scancel -n pm_$full -u js16012; E=$(sbatch --parsable --dependency=afterok:$J --job-name=pm_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch); echo "eval $full $E"; done
done
