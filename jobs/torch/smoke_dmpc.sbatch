#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa; rm -rf /scratch/js16012/tmp/bypass/smoke_dmpc
for env in pusht cube; do
  for spec in "u3|--wp_unroll 3 --wp_act_coeff 0.1"; do n=smoke_${env}_${spec%%|*}; x=${spec#*|}; SECONDS=0
    /scratch/js16012/envs/hjepa/bin/python train_l3.py --name $n --seed 42 --mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --config ${env}_hjepa_l2_seg --pretrained /scratch/js16012/hjepa_home/ckpts/$env/${env}_hjepa_l2/seed42/${env}_hjepa_l2_object.ckpt --cache /scratch/js16012/hjepa_home/l3cache/${env}_l1_train.pt --val_cache /scratch/js16012/hjepa_home/l3cache/${env}_l1_val.pt --out_root /scratch/js16012/tmp/bypass/smoke_dmpc --init_from /scratch/js16012/hjepa_home/ckpts/$env/${env}_l2o_fixed2/seed42/${env}_l2o_fixed2_object.ckpt --wp_coeff 0.1 --wp_every 8 --wp_states 32 --wp_inner 12 $x --epochs 1 --steps_per_epoch 48 --log_every 8 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "step|epoch|rror|Trace|saved|assert" | tail -9 | cut -c1-600
    echo "SMOKE_END $n ${SECONDS}s"
  done
done
