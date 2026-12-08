#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 29: imagined move for pushed actions over a grid of push sizes and for actions at the edge of the planner's box. CPU only.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa
/scratch/js16012/envs/hjepa/bin/python diag_anchor_k.py ${ENVN:?} 2 $(cat /scratch/js16012/tmp/bypass/wp_arms_${ENVN}.txt) 2>&1 | grep -v -i warn | cut -c1-200 | tail -150
