#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# quick pass first (smoke); the real pass only if it succeeds
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/H-JEPA_official/h_jepa; PY="/scratch/js16012/envs/hjepa/bin/python -W ignore diag_planspread.py"
LM_QUICK=1 $PY ${ENVN:?} ${ARM:?} || { echo SMOKE FAILED; exit 1; }
$PY $ENVN $ARM
