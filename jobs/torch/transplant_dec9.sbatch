#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --job-name=transplant
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 9: latent-action transplant test (transplant_prediction_dec9.md). CPU only, nothing trained. Args: env list. TQUICK=1 for the smoke run.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/tmp/bypass
/scratch/js16012/envs/hjepa/bin/python transplant_dec9.py "$@" 2>&1 | grep -v -i warn
echo "== done $(date)"
