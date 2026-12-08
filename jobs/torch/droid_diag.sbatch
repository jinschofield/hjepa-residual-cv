#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: DROID open-loop evaluation with the per-call top-level planning log, three models on ONE GPU, planner seed 1.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
H=$HJEPA_HOME; D=$H/results/diag/ambition_droid; mkdir -p $D; cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0; pids=""
for N in ${FULLS:?}; do o=$D/${N}_p1_eval; [ -f $o/eval.csv ] && { echo "done $N"; continue; }; rm -rf $o $D/${N}_p1.jsonl; mkdir -p $o
  ( HJEPA_DIAG=$D/${N}_p1.jsonl /scratch/js16012/envs/hjepa/bin/python eval.py --config-name droid_l2 policy=$H/ckpts/droid/$N/seed42/${N}_object.ckpt seed=1 output.dir=$o hydra.run.dir=$o/hydra 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "Frechet|ATE|episodes in|rror|Traceback|clips " | sed -u "s/^/[$N] /" | cut -c1-300 ) & pids="$pids $!"
done
rc=0; for p in $pids; do wait $p || rc=1; done; echo "rc=$rc elapsed=${SECONDS}s"; wc -l $D/*.jsonl; exit $rc
