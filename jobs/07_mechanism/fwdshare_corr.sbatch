#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --job-name=fws_corr
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 9: forward share (diag_why part B) for every model in the anchor_k lists, for the across-model correlation with success. CPU only, nothing trained.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/H-JEPA_official/h_jepa
for E in scene fourroom cube ant pusht; do
  echo "== $E $(date)"
  /scratch/js16012/envs/hjepa/bin/python diag_why.py $E corr $(cat /scratch/js16012/tmp/bypass/fws_arms_$E.txt) 2>&1 | grep -v -i warn | grep -E "^(skip|ERR|done|[a-z_0-9.]+ \| true)" | cut -c1-300
done
echo "== all done $(date)"
