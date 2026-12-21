#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --job-name=bm16_rh_cpu
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
# Dec 17 residual-only heads: runs the Dec 13 launcher (t2g/train.sbatch: caches + heads, same recipe) on CPU for UNITS and KINDS. SMOKE=1 = 30 episodes, tiny heads.
export DEV=cpu CUDA_VISIBLE_DEVICES= RESUB=1 OMP_NUM_THREADS=16; bash /scratch/js16012/tmp/bypass/t2g/train.sbatch; rc=$?
[ -n "${SMOKE:-}" ] && [ $rc = 0 ] && date > /scratch/js16012/tmp/bypass/bm16/SMOKE_OK_rh; exit $rc
