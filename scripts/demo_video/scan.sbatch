#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/hjepa_vision_demo/%x_%j.out
# Dec 9: (1) position read-outs for the two fd2 checkpoints (training episodes only); (2) the failure scan of the plain sweep (RULE_failure_task.md).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/hjepa_vision_demo; K=$HJEPA_HOME/ckpts/ant
if [ ! -f $K/l2o_fixed2_fd2/seed42/pos_probe.pt ] || [ ! -f $K/l2o_fact_fixed2_resid_fd2/seed42/pos_probe.pt ]; then
  (cd /scratch/js16012/H-JEPA_official/h_jepa && $P fit_posprobe.py ant l2o_fixed2_fd2 l2o_fact_fixed2_resid_fd2 2>&1 | grep -v -i warn | grep -E "ERR|saved|skip|done|Trace|Error" | cut -c1-400)
fi
$P $D/failure_scan.py $D/runs/sweep_valid $K/l2o_fixed2_fd2/seed42/pos_probe.pt $HJEPA_HOME/results/l2o_fact_fixed2_resid_fd2/ant_l2_seg/p42/metrics.yaml $D/scan
