#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# quick pass first (smoke), then the real pass: only the two split searches (SN_SPLIT=1, SN_PART=C)
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} CUDA_VISIBLE_DEVICES= SN_SPLIT=1 SN_PART=C
cd /scratch/js16012/H-JEPA_official/h_jepa; PY="/scratch/js16012/envs/hjepa/bin/python -W ignore diag_startnoise.py"
LM_QUICK=1 $PY ${ENVN:?} xq__${ARM:?} $ARM 2>&1 || { echo SMOKE FAILED; exit 1; }
$PY $ENVN x__$ARM $ARM 2>&1
