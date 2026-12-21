#!/bin/bash
# Dec 13 phase 2 submission (after phase-1 T2G train job $1 so the plain/both caches exist). Appends to jobs_cov.txt.
D=/scratch/js16012/tmp/bypass/t2g; cd $D
HEADS="l2o_fixed2:25 l2o_fixed2:10 l2o_fact_uni_resid:25 l2o_fact_uni_resid:10 l2o_fact_fixed2_resid:100 l2o_fact_fixed2_resid:25 l2o_fact_fixed2_resid:10 l2o_rand_uni:25 l2o_rand_uni:10"
JC=$(HEADS="$HEADS" EP_SEED=0 sbatch --parsable --job-name=t2g_cov_train --dependency=afterok:$1 --export=ALL cov_train.sbatch); echo "cov_train $JC" | tee jobs_cov.txt
for h in $HEADS; do u=${h%%:*}; p=${h##*:}
  for c in ant_l2_seg ant_l2_seg_d5; do
    j=$(FULL=$u KIND=qrl HEADDIR=qrl_f$p EVALCFG=$c TAG=$c OVERRIDES= sbatch --parsable --job-name=t2g_cov_${u}_f${p}_${c#ant_l2_seg} --dependency=afterok:$JC --export=ALL eval.sbatch)
    echo "$u f$p $c $j" | tee -a jobs_cov.txt; done; done
