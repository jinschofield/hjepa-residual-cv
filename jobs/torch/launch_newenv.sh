#!/bin/bash
# Dec 1: everything downstream of a new environment's base model, submitted ahead so nothing waits: caches (GPU), the authors' model as the reference (GPU),
# four top levels on CPU nodes (plain fixed stride, length loss, residual, all three), and their evaluations (GPU).
# usage: launch_newenv.sh ENV "chunk1 chunk2 chunk3" "EVALCFG suffixes, e.g. '' or '' _d1"
E=$1; read -a C <<< "$2"; SUF=("${@:3}"); [ ${#SUF[@]} -eq 0 ] && SUF=(""); H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass
DEP="afterok:${C[0]}"; for c in "${C[@]:1}"; do DEP="$DEP?afterok:$c"; done
CA=$(sbatch --parsable --dependency=$DEP --job-name=cache_$E --export=ALL,ENVN=$E $B/newenv_cache.sbatch); echo "$E cache $CA"
for s in "${SUF[@]}"; do echo "$E authors' model ${E}_l2$s: $(sbatch --parsable --dependency=$DEP --job-name=pp_${E}$s --export=ALL,ENV=$E,EVALCFG=${E}_l2$s,PSEEDS="42 43 44" $B/pack_eval_plain.sbatch)"; done
COMMON="--level 2 --config ${E}_hjepa_l2_seg --pretrained $H/ckpts/$E/${E}_hjepa_l2/seed42/${E}_hjepa_l2_object.ckpt --cache $H/l3cache/${E}_l1_train.pt --val_cache $H/l3cache/${E}_l1_val.pt --out_root $H/ckpts/$E"
F="--mode fixed --stride 2 --d_min 2 --d_max 2"; U="--mode random --d_min 1 --d_max 3 --hist 1:0.34;2:0.33;3:0.33"
for spec in "fixed2|$F" "fact_uni_resid|$U --factored_lambda 0 --factored_mode resid" "rand_uni|$U" "fact_fixed2_resid|$F --factored_lambda 0 --factored_mode resid"; do n=${E}_l2o_${spec%%|*}; J=$CA; kind=afterok
  for k in 1 2 3 4 5; do J=$(sbatch --parsable --dependency=$kind:$J --mem=48G --job-name=ct_$n --export=ALL,ENVDIR=$E,NAME=$n,COMMON="$COMMON ${spec#*|}",EXTRA="" $B/train_cpu.sbatch); kind=afterany; done
  for s in "${SUF[@]}"; do ev=$(sbatch --parsable --dependency=afterok:$J --job-name=pm_${n}$s --export=ALL,ENV=$E,FULL=$n,HELD=2,EVALCFG=${E}_l2_seg$s $B/pack_eval.sbatch); echo "$n: last CPU chunk $J, eval${s:- standard} $ev"; done
done
