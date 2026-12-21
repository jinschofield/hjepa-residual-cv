#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
#SBATCH --time=12:00:00
# Two top-level arms as two processes on one A100. ARMS = names from the table below. train_l3 resumes from resume.pt after a requeue.
source /scratch/js16012/burst_reacher/jobs/common.sh; export OMP_NUM_THREADS=4; cd $R/h_jepa; E=reacher; H=$HJEPA_HOME; SECONDS=0; pids=""
COMMON="--level 2 --config ${E}_hjepa_l2_seg --pretrained $H/ckpts/$E/${E}_hjepa_l2/seed42/${E}_hjepa_l2_object.ckpt --cache $H/l3cache/${E}_l1_train.pt --val_cache $H/l3cache/${E}_l1_val.pt --out_root $H/ckpts/$E"
flags() { case $1 in
  reacher_l2o_fixed2) echo "--mode fixed --stride 2 --d_min 2 --d_max 2";;
  reacher_l2o_rand_uni) echo "--mode random --d_min 1 --d_max 3 --hist 1:0.34;2:0.33;3:0.33";;
  reacher_l2o_fact_fixed2_resid) echo "--mode fixed --stride 2 --d_min 2 --d_max 2 --factored_lambda 0 --factored_mode resid";;
  reacher_l2o_fact_uni_resid) echo "--mode random --d_min 1 --d_max 3 --hist 1:0.34;2:0.33;3:0.33 --factored_lambda 0 --factored_mode resid";; esac; }
for name in ${ARMS:?}; do [ -f $H/ckpts/$E/$name/seed42/DONE ] && { echo "already finished: $name"; continue; }
  ( $P train_l3.py --name $name --seed 42 $COMMON $(flags $name) --log_every 2000 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "step|epoch|rror|Trace|saved|mode" | sed -u "s/^/[$name] /" ) & pids="$pids $!"; done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for name in $ARMS; do [ -f $H/ckpts/$E/$name/seed42/DONE ] || rc=1; done; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
