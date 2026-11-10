#!/bin/bash
# UG-STR correctness test 7: the same twin, tasks and planner seed run twice must give identical physical traces.
H=/scratch/js16012/hjepa_home; R=/scratch/js16012/H-JEPA_official; ENV=${1:?}; ARM=${2:?}; TASKS=${3:?}; DEP=${4:-}
CFG=ant_l2_seg; [ "$ENV" = pusht ] && CFG=pusht_l2_seg; d_=""; [ -n "$DEP" ] && d_="--dependency=afterok:$DEP"
for rep in 1 2; do OUT=$H/results/ugstr/$ENV/$ARM/determinism_det/rep$rep; mkdir -p $OUT
  j=$(sbatch --parsable --account=torch_pr_236_cds --partition=h200_cds,h200_public,a100_cds,l40s_public $d_ --time=00:40:00 --job-name=ug_detd_${ENV}_$rep --export=ALL,HJEPA_TRACE_STATE=1,HJEPA_SETTLE_SEED=1,HJEPA_DETERMINISTIC=1,CUBLAS_WORKSPACE_CONFIG=:4096:8,POLICY=$H/ckpts/$ENV/${ARM}_fd2/seed42/${ARM}_fd2_object.ckpt,EVALCFG=$CFG,OUTDIR=$OUT,SEED=42,OVERRIDES="load_eval_trajs_path=$TASKS eval.num_eval=6 eval.eval_budget=40" $R/scripts/slurm_nyu/hjepa_eval.sbatch)
  echo "determinism $ENV rep $rep job $j"; done
