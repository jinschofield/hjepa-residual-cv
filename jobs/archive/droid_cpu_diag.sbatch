#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:50:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: DROID, CPU only: the waypoint check (W, and how short the imagined plan stops) and the imagined move for pushed and in-range actions.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa
if [ "${WHICH:?}" = wp ]; then /scratch/js16012/envs/hjepa/bin/python diag_waypoint.py droid ${TAG:?} ${ARMS:?} 2>&1 | grep -v -i warn | grep -E "ERR|saved|skip|done|Trace|Error|droid" | cut -c1-700 | tail -40
else /scratch/js16012/envs/hjepa/bin/python diag_anchor_k.py droid 3 ${ARMS:?} 2>&1 | grep -v -i warn | cut -c1-240 | tail -40; fi
