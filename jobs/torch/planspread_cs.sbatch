#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# twin-safe copy: leaves at once if the arm's result is already complete; quick pass first, real pass only if it succeeds
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} CUDA_VISIBLE_DEVICES=
O=$HJEPA_HOME/results/diag/planspread_${ENVN:?}__${ARM:?}.json
grep -qs '"complete": true' $O && { echo "already complete: $O"; exit 0; }
cd /scratch/js16012/H-JEPA_official/h_jepa; PY="/scratch/js16012/envs/hjepa/bin/python -W ignore diag_planspread.py"
LM_QUICK=1 $PY $ENVN $ARM || { echo SMOKE FAILED; exit 1; }
grep -qs '"complete": true' $O && { echo "already complete: $O"; exit 0; }
$PY $ENVN $ARM
