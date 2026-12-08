#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
cd /scratch/js16012/H-JEPA_official/h_jepa; base=pusht_l2o_fixed2
for spec in "a|--wp_coeff 0.1 --wp_every 8 --wp_states 32 --cmp_P 1 --cmp_m 3 --wp_inner 12 --wp_unroll 3" "c|--cmp_P 2 --cmp_m 4 --wp_inner 12 --wp_unroll 3" "f|--fh_K 8 --fh_every 8 --fh_states 16 --wp_inner 12 --wp_unroll 3" "g|--fh_K 8 --fh_every 8 --fh_states 16 --wp_inner 30 --wp_unroll 3"; do t=${spec%%|*}; rm -rf /scratch/js16012/tmp/bypass/smoke_cmp2_$t
  /scratch/js16012/envs/hjepa/bin/python train_l3.py --name smoke --seed 42 --mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --config pusht_hjepa_l2_seg --pretrained /scratch/js16012/hjepa_home/ckpts/pusht/pusht_hjepa_l2/seed42/pusht_hjepa_l2_object.ckpt --cache /scratch/js16012/hjepa_home/l3cache/pusht_l1_train.pt --val_cache /scratch/js16012/hjepa_home/l3cache/pusht_l1_val.pt --out_root /scratch/js16012/tmp/bypass/smoke_cmp2_$t --init_from /scratch/js16012/hjepa_home/ckpts/pusht/$base/seed42/${base}_object.ckpt ${spec#*|} --cmp_every 8 --cmp_states 16 --epochs 1 --steps_per_epoch 16 --log_every 16 2>&1 | grep --line-buffered -E "^\[Epoch|rror|Trace" | sed -u 's/pred [0-9.]* sigreg [0-9.]* dur [0-9.]* dur_acc [0-9.]* //' | cut -c1-300
  echo "SMOKE_END $t: ${spec#*|}"
done
