#!/bin/bash
# Resubmit one counterfactual run after its current job ends (chunks already written are skipped by the chunked evaluator).
# usage: continue_oracle.sh <env> <arm> <setting A|B> <d> <tasks.pt> <num_eval>
H=/scratch/js16012/hjepa_home; R=/scratch/js16012/H-JEPA_official; ENV=$1; ARM=$2; S=$3; d=$4; TASKS=$5; N=$6; SP=${SEED_P:-42}
P="h200_cds,h200_public,a100_cds,l40s_public"
if [ "$ENV" = ant ]; then CFG=ant_l2_seg; declare -A HA=([1]=18 [2]=9 [3]=6); HB=9; else CFG=pusht_l2_seg; declare -A HA=([1]=16 [2]=8 [3]=5); HB=8; fi
HZ=$HB; [ $S = A ] && HZ=${HA[$d]}; BT=""; [ "${BUDGET:-40}" != "40" ] && BT="b${BUDGET}/"; OUT=$H/results/ugstr/$ENV/$ARM/$S/${BT}fd$d/p$SP
name=ug_${ENV}_${ARM}_${S}_${BT%/}fd${d}_p$SP; [ "$SP" = 42 ] && [ -z "$BT" ] && name=ug_${ENV}_${ARM}_${S}_fd$d; prev=$(squeue -u js16012 -h -o "%i %j" | awk -v n=$name '$2==n{print $1}' | sort -n | tail -1); dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"
OV="load_eval_trajs_path=$TASKS eval.num_eval=$N eval.eval_budget=${BUDGET:-40} hierarchical_plan_config.level2.horizon=$HZ"
j=$(sbatch --parsable --account=torch_pr_236_cds --partition=$P $dep --time=03:30:00 --job-name=$name --export=ALL,HJEPA_TRACE_STATE=1,HJEPA_SETTLE_SEED=1,HJEPA_DETERMINISTIC=1,CUBLAS_WORKSPACE_CONFIG=:4096:8,POLICY=$H/ckpts/$ENV/${ARM}_fd$d/seed42/${ARM}_fd${d}_object.ckpt,EVALCFG=$CFG,OUTDIR=$OUT,SEED=$SP,OVERRIDES="$OV" $R/scripts/slurm_nyu/hjepa_eval.sbatch)
echo "continuation $name after ${prev:-none} -> job $j"
