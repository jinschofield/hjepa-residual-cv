#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=l40s_public,a100_cds,h200_cds,h200_public
#SBATCH --gres=gpu:1
#SBATCH --job-name=droid_smoke
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Smoke test of the DROID segmented level-2 path: 40 training steps of a random short-biased level 2 on the val cache, a forced-duration-3 twin, and a 2-clip offline eval.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 HJEPA_CKPT_ENV=droid
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0; H=$HJEPA_HOME; P=/scratch/js16012/envs/hjepa/bin/python
rm -rf $H/ckpts/droid/droid_smoke_rand/seed42 $H/ckpts/droid/droid_smoke_rand_fd3 $H/results/droid/droid_smoke_rand_fd3
$P train_l3.py --name droid_smoke_rand --level 2 --mode random --d_min 2 --d_max 4 --hist "2:0.6;3:0.3;4:0.1" --config droid_hjepa_l2_seg \
  --pretrained $H/ckpts/droid/droid_hjepa_l2/seed1/droid_hjepa_l2_object.ckpt --cache $H/l3cache/droid_l1_val.pt --val_cache $H/l3cache/droid_l1_val.pt \
  --out_root $H/ckpts/droid --epochs 1 --steps_per_epoch 40 --log_every 10 --ckpt_every 0 2>&1 | grep --line-buffered -v -i "warn\|deprecat"; echo "train rc=${PIPESTATUS[0]}"
$P make_forced_dur.py droid_smoke_rand droid_smoke_rand_fd3 3 && \
$P eval.py --config-name droid_l2 policy=$H/ckpts/droid/droid_smoke_rand_fd3/seed42/droid_smoke_rand_fd3_object.ckpt seed=1 num_eval=2 output.dir=$H/results/droid/droid_smoke_rand_fd3/droid_l2/p1 hydra.run.dir=$H/results/droid/droid_smoke_rand_fd3/droid_l2/p1/hydra 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | tail -40; echo "eval rc=${PIPESTATUS[0]}"
echo "SMOKE done rc=$? elapsed=${SECONDS}s"
