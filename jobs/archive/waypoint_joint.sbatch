#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= WP_N=128
cd /scratch/js16012/H-JEPA_official/h_jepa; L=$HJEPA_HOME/l3cache
for r in fixed2 rand_uni rand_short rand_long; do
  WP_CACHE=$L/joint_seg_${r}_l1_val.pt /scratch/js16012/envs/hjepa/bin/python diag_waypoint.py ant joint_$r seg_$r 2>&1 | grep -E "ERR|saved|skip" | cut -c1-600
  WP_CACHE=$L/joint_pusht_seg_${r}_l1_train.pt /scratch/js16012/envs/hjepa/bin/python diag_waypoint.py pusht joint_$r pusht_seg_$r 2>&1 | grep -E "ERR|saved|skip" | cut -c1-600
done
