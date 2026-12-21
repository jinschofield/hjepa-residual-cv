#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --job-name=flops_pusht
#SBATCH --output=/scratch/js16012/hjepa_talks/cv_thu/compute/flops_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
cd /scratch/js16012/hjepa_talks/cv_thu/compute/src && /scratch/js16012/envs/hjepa/bin/python flops_pusht_resid.py
