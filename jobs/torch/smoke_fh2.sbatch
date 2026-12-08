#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa; env=pusht; base=pusht_l2o_fixed2
for inner in 24 36 48; do rm -rf /scratch/js16012/tmp/bypass/smoke_fh2_$inner; SECONDS=0
  /scratch/js16012/envs/hjepa/bin/python train_l3.py --name smoke --seed 42 --mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --config pusht_hjepa_l2_seg --pretrained /scratch/js16012/hjepa_home/ckpts/$env/pusht_hjepa_l2/seed42/pusht_hjepa_l2_object.ckpt --cache /scratch/js16012/hjepa_home/l3cache/pusht_l1_train.pt --val_cache /scratch/js16012/hjepa_home/l3cache/pusht_l1_val.pt --out_root /scratch/js16012/tmp/bypass/smoke_fh2_$inner --init_from /scratch/js16012/hjepa_home/ckpts/$env/$base/seed42/${base}_object.ckpt --fh_K 8 --fh_every 16 --fh_states 16 --wp_inner $inner --wp_unroll 3 --epochs 1 --steps_per_epoch 64 --log_every 32 2>&1 | grep --line-buffered -E "^\[Epoch|rror|Trace" | cut -c80-300
  echo "SMOKE_END inner $inner ${SECONDS}s"
done
