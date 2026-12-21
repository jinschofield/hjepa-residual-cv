#!/bin/bash
H=/scratch/js16012/hjepa_home; R=/scratch/js16012/H-JEPA_official
until [ "$(squeue -u js16012 -h -n graft_pusht,graft_cube,graft_ant | wc -l)" = 0 ]; do sleep 30; done
for spec in "pusht|pusht_l2o_rand_uni" "pusht|pusht_l2o_fixed2" "cube|cube_l2o_rand_uni" "cube|cube_l2o_fixed2" "ant|l2o_rand_uni"; do e=${spec%%|*}; t=${spec##*|}_graft_fd2; [ -f $H/ckpts/$e/$t/seed42/${t}_object.ckpt ] || { echo "missing $t"; continue; }
  for s in 42 43 44; do o=$H/results/$t/${e}_l2_seg/p$s; mkdir -p $o; J=$(sbatch --parsable --job-name=ev_${t}_${e}_l2_seg_p$s --export=ALL,TWIN_SRC=${spec##*|},HELD=2,ENV=$e,POLICY=$H/ckpts/$e/$t/seed42/${t}_object.ckpt,EVALCFG=${e}_l2_seg,OUTDIR=$o,SEED=$s $R/scripts/slurm_nyu/eval_with_twin.sbatch); echo "eval $t p$s $J"; done; done
cat $H/results/diag/graft.json | head -c 3000
