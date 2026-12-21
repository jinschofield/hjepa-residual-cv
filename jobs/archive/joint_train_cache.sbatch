#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 25: training-set level-1 caches for the four jointly trained Push-T models, four processes on ONE GPU, so that the
# empowerment measure on them uses the same amount of data as on the frozen models (the validation set has ~180 segments).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
cd /scratch/js16012/H-JEPA_official/h_jepa; H=$HJEPA_HOME; pids=""
for ARM in pusht_seg_fixed2 pusht_seg_rand_uni pusht_seg_rand_short pusht_seg_rand_long; do D=$H/ckpts/pusht/$ARM/seed42; C=$H/l3cache/joint_${ARM}_l1_train.pt
  [ -f $C ] || ( /scratch/js16012/envs/hjepa/bin/python l3_cache.py --split train --level 1 --pretrained $D/${ARM}_object.ckpt --config $D/config.yaml --out $C 2>&1 | grep -v -i warn | tail -4 | sed "s/^/[$ARM] /" ) & pids="$pids $!"; done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
for p in $pids; do wait $p; done; kill $mon 2>/dev/null; ls -la $H/l3cache/joint_pusht_seg_*_l1_train.pt; echo "rc=0 done"
