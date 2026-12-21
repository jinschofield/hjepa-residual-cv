#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 29: the hallucination checks on EVERY top-level model of an environment (candidate predictors of planning success), CPU only.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
[ ${ENVN:?} = pusht ] && export BP_CACHE=/scratch/js16012/hjepa_home/l3cache/pusht_l1_train.pt
cd /scratch/js16012/H-JEPA_official/h_jepa
/scratch/js16012/envs/hjepa/bin/python diag_halluc.py $ENVN $(cat /scratch/js16012/tmp/bypass/halluc_arms_rbR_${ENVN}.txt) 2>&1 | grep -v -i warn | grep -E "ERR|saved|skip" | tail -40
