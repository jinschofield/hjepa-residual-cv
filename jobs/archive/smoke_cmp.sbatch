#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa; rm -rf /scratch/js16012/tmp/bypass/smoke_cmp
U="--mode random --d_min 1 --d_max 3 --hist 1:0.34;2:0.33;3:0.33 --factored_lambda 0 --factored_mode resid"; F="--mode fixed --stride 2 --d_min 2 --d_max 2"
for spec in "pusht|pusht_|pusht_l1|pusht_l2o_fixed2|4|2|$F" "pusht|pusht_|pusht_l1|pusht_l2o_fact_uni_resid|4|2|$U" "ant|ant_|l1|l2o_fact_uni_resid|3|3|$U"; do IFS='|' read env cp cache base m P mode <<< "$spec"; SECONDS=0
  /scratch/js16012/envs/hjepa/bin/python train_l3.py --name smoke_$base --seed 42 $mode --level 2 --config ${cp}hjepa_l2_seg --pretrained /scratch/js16012/hjepa_home/ckpts/$env/${cp}hjepa_l2/seed42/${cp}hjepa_l2_object.ckpt --cache /scratch/js16012/hjepa_home/l3cache/${cache}_train.pt --val_cache /scratch/js16012/hjepa_home/l3cache/${cache}_val.pt --out_root /scratch/js16012/tmp/bypass/smoke_cmp --init_from /scratch/js16012/hjepa_home/ckpts/$env/$base/seed42/${base}_object.ckpt --cmp_P $P --cmp_m $m --cmp_every 8 --cmp_states 16 --wp_inner 12 --wp_unroll 3 --epochs 1 --steps_per_epoch 48 --log_every 16 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "^\[Epoch|rror|Trace|assert|composition" | sed -u 's/pred .* ind_wp/ind_wp/' | tail -6 | cut -c1-330
  echo "SMOKE_END $base ${SECONDS}s"
done
