#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa; rm -rf /scratch/js16012/tmp/bypass/smoke_wp
/scratch/js16012/envs/hjepa/bin/python train_l3.py --name smoke --seed 42 --mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --config fourroom_hjepa_l2_seg --pretrained /scratch/js16012/hjepa_home/ckpts/fourroom/fourroom_hjepa_l2/seed42/fourroom_hjepa_l2_object.ckpt --cache /scratch/js16012/hjepa_home/l3cache/fourroom_l1_train.pt --val_cache /scratch/js16012/hjepa_home/l3cache/fourroom_l1_val.pt --out_root /scratch/js16012/tmp/bypass/smoke_wp --wp_coeff 0.1 --epochs 1 --steps_per_epoch 60 2>&1 | grep -v -i "warn\|deprecat" | grep -E "step|epoch|rror|Trace|saved" | tail -25 | cut -c1-700
