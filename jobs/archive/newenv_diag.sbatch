#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 2: do the new environments show the failure signals our fixes act on?  W and the plan's shortfall (diag_waypoint), and the imagined move for far and in-range actions (diag_anchor_k).  ENVN, TAG, ARMS.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa; P=/scratch/js16012/envs/hjepa/bin/python
$P diag_anchor_k.py ${ENVN:?} 2 ${ARMS:?} 2>&1 | grep -v -i warn | cut -c1-260 | tail -30; echo "ANCHOR_END"
$P diag_waypoint.py $ENVN ${TAG:?} $ARMS 2>&1 | grep -v -i warn | grep -E "ERR|saved|skip|done|Trace|Error" | cut -c1-500; echo "WP_END"
