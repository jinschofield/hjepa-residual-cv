#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 27: hallucination checks of the top-level action against the real data, CPU only, one environment per job.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
export BP_CACHE=/scratch/js16012/hjepa_home/l3cache/pusht_l1_train.pt
cd /scratch/js16012/H-JEPA_official/h_jepa; P=$([ ${ENVN:?} = ant ] || echo ${ENVN}_)
ARMS=""; for a in l2o_fixed2 l2o_rand_uni l2o_fact_uni_resid; do for s in "" _ts43 _ts44; do ARMS="$ARMS ${P}${a}${s}"; done; done
/scratch/js16012/envs/hjepa/bin/python diag_halluc.py $ENVN $ARMS 2>&1 | grep -v -i warn | tail -60
