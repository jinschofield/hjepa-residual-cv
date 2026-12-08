#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa; /scratch/js16012/envs/hjepa/bin/python diag_waypoint.py ${ENVN:?} ${TAG:?} ${ARMS:?} 2>&1 | grep -v -i warn | grep -E "ERR|saved|skip|done|Trace|Error|diag_waypoint.py\", line|episodes" | cut -c1-500
