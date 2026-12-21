#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 29: is the top-level action code organised by length?  CPU only, one environment per job.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa
/scratch/js16012/envs/hjepa/bin/python diag_lenaxis.py ${ENVN:?} ${ARMS:?} 2>&1 | grep -v -i warn | tail -60
