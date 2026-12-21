#!/bin/bash
# Nov 25: the bypass and its skip-only control on DROID, always with the inverse-dynamics recipe, uniform lengths two to four, held three.
H=/scratch/js16012/hjepa_home; R=/scratch/js16012/H-JEPA_official; ACC=torch_pr_236_cds; P=${P:?}
DR="--level 2 --config droid_hjepa_l2_seg --pretrained $H/ckpts/droid/droid_hjepa_l2/seed1/droid_hjepa_l2_object.ckpt --cache $H/l3cache/droid_l1_train.pt --val_cache $H/l3cache/droid_l1_val.pt --out_root $H/ckpts/droid --epochs 5 --steps_per_epoch 20000 --ckpt_every 2500 --idm_coeff 50 --action_sigreg_coeff 0.005"
U="--mode random --d_min 2 --d_max 4 --hist 2:0.34;3:0.33;4:0.33"
for spec in "fact_uni_lam0_idm|--factored_lambda 0" "fact_uni_resid_idm|--factored_lambda 0 --factored_mode resid"; do base=droid_l2o_${spec%%|*}; extra=${spec##*|}
  for ts in 42 43 44; do name=$base$([ $ts = 42 ] || echo _ts$ts); DEP=""
    for c in 1 2 3; do J=$(sbatch --parsable --account=$ACC --partition=$P $DEP --job-name=$name --export=ALL,ENVDIR=droid,NAME=$name,SEED=42,TRAIN_SEED=$ts,ARGS="$U $DR $extra" $R/scripts/slurm_nyu/l3_train.sbatch); DEP="--dependency=afterany:$J"; done
    echo "train $name last chunk $J"; twin=${name}_fd3
    for s in 1 2 3; do out=$H/results/droid/$twin/droid_l2/p$s; E=$(sbatch --parsable --account=$ACC --partition=$P --dependency=afterok:$J --job-name=ev_${twin}_droid_l2_p$s --export=ALL,TWIN_SRC=$name,HELD=3,ENV=droid,POLICY=$H/ckpts/droid/$twin/seed42/${twin}_object.ckpt,EVALCFG=droid_l2,OUTDIR=$out,SEED=$s,EVAL_SCRIPT=droid_eval $R/scripts/slurm_nyu/eval_with_twin.sbatch); echo "eval $twin p$s $E"; done
  done
done
