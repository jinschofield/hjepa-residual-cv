#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 27: per-raw-dimension effect of the top-level action, CPU only, one environment per job.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/H-JEPA_official/h_jepa
BP_N=96 /scratch/js16012/envs/hjepa/bin/python diag_jaccol.py ${ENVN:?} $(cat /scratch/js16012/tmp/bypass/jaccol_arms_${ENVN}.txt) 2>&1 | grep -v -i warn | tail -40
