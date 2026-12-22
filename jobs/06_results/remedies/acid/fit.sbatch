#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --array=0-4
#SBATCH --output=/scratch/js16012/tmp/bl22/acid/logs/%x_%A_%a.out
# Dec 22: inverse model of the ACID baseline on REAL top-level transitions of the training cache, one array task per environment (plain top level, training seed 42).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
ENVS=(ant fourroom pusht cube scene); E=${ENVS[$SLURM_ARRAY_TASK_ID]}; P=${E}_; [ $E = ant ] && P=""
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0
/scratch/js16012/envs/hjepa/bin/python fit_acid_idm.py $E ${P}l2o_fixed2 2>&1 | grep -v -i "warn\|deprecat"; rc=${PIPESTATUS[0]}
[ -f $HJEPA_HOME/ckpts/$E/${P}l2o_fixed2/seed42/acid_idm.pt ] || rc=7
echo "rc=$rc elapsed=${SECONDS}s env=$E"; exit $rc
