#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: DROID, CPU only: can the segment length be read from the top-level action alone (15-nearest-neighbour read-out, lengths 2, 3, 4)?
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa
/scratch/js16012/envs/hjepa/bin/python diag_lenaxis_droid.py droid ${ARMS:?} 2>&1 | grep -v -i warn | tail -40 | cut -c1-500
