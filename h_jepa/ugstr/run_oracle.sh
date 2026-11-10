#!/bin/bash
# UG-STR milestone 1: counterfactual held-duration rollouts from identical training snapshots.
# usage: run_oracle.sh <env ant|pusht> <arm e.g. l2o_rand_uni|pusht_l2o_rand_uni> <tasks.pt> <num_eval> [dependency]
# Settings: A = matched physical horizon (level-2 horizon rescaled so d x segments is constant), B = legacy (original horizon for every d).
H=/scratch/js16012/hjepa_home; R=/scratch/js16012/H-JEPA_official; ENV=${1:?}; ARM=${2:?}; TASKS=${3:?}; N=${4:?}; DEP=${5:-}
P="h200_cds,h200_public,a100_cds,l40s_public"; LOG=/scratch/js16012/tmp/antmaze_jobs.txt
if [ "$ENV" = ant ]; then CFG=ant_l2_seg; declare -A HA=([1]=18 [2]=9 [3]=6); HB=9; else CFG=pusht_l2_seg; declare -A HA=([1]=16 [2]=8 [3]=5); HB=8; fi
BUDGET=${BUDGET:-40}; SP=${SEED_P:-42}; d_=""; [ -n "$DEP" ] && d_="--dependency=afterok:$DEP"
for S in A B; do for d in 1 2 3; do
  HZ=${HB}; [ $S = A ] && HZ=${HA[$d]}
  BT=""; [ "${BUDGET:-40}" != "40" ] && BT="b${BUDGET}/"; OUT=$H/results/ugstr/$ENV/$ARM/$S/${BT}fd$d/p$SP; mkdir -p $OUT
  OV="load_eval_trajs_path=$TASKS eval.num_eval=$N eval.eval_budget=$BUDGET hierarchical_plan_config.level2.horizon=$HZ"
  j=$(sbatch --parsable --account=torch_pr_236_cds --partition=$P $d_ --time=02:30:00 --job-name=ug_${ENV}_${ARM}_${S}_${BT%/}fd${d}_p$SP --export=ALL,HJEPA_TRACE_STATE=1,HJEPA_SETTLE_SEED=1,HJEPA_DETERMINISTIC=1,CUBLAS_WORKSPACE_CONFIG=:4096:8,POLICY=$H/ckpts/$ENV/${ARM}_fd$d/seed42/${ARM}_fd${d}_object.ckpt,EVALCFG=$CFG,OUTDIR=$OUT,SEED=$SP,OVERRIDES="$OV" $R/scripts/slurm_nyu/hjepa_eval.sbatch)
  echo "ugstr oracle $ENV $ARM setting $S d=$d horizon $HZ budget $BUDGET planner seed $SP -> job $j" | tee -a $LOG
done; done
