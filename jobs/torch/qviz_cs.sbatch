#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# twin-safe copy: leaves at once if the picture file already exists; quick pass first, real pass only if it succeeds
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} CUDA_VISIBLE_DEVICES=
O=$HJEPA_HOME/results/diag/qviz_${ENVN:?}.json; [ -s $O ] && { echo "already there: $O"; exit 0; }
cd /scratch/js16012/H-JEPA_official/h_jepa; PY="/scratch/js16012/envs/hjepa/bin/python -W ignore diag_qviz.py"; p=""; [ $ENVN = fourroom ] && p=fourroom_
QV_QUICK=1 $PY $ENVN ${p}l2o_fixed2 ${p}l2o_rand_uni || { echo SMOKE FAILED; exit 1; }
[ -s $O ] && { echo "already there: $O"; exit 0; }
$PY $ENVN
