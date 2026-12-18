#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=collapse
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 10: collapse up the hierarchy (collapse_prediction_dec10.md). CPU only, nothing trained. Args: PART ENV [ENV ...]; CQUICK=1 smoke.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/tmp/bypass
for pe in "$@"; do
  /scratch/js16012/envs/hjepa/bin/python collapse_dec10.py ${pe//:/ } 2>&1 | grep -v -i warn
done
echo "== done $(date)"
