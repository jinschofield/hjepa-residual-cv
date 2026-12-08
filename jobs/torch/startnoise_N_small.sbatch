#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# N1-N4 only (no search) for every arm in one job: a quick smoke first, the real runs only if it passes.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} CUDA_VISIBLE_DEVICES= SN_PART=N
cd /scratch/js16012/H-JEPA_official/h_jepa; PY="/scratch/js16012/envs/hjepa/bin/python -W ignore diag_startnoise.py"
LM_QUICK=1 $PY fourroom smokeNs_ll fourroom_l2o_rand_uni 2>&1 | tail -3 && LM_QUICK=1 $PY fourroom smokeNs_pl fourroom_l2o_fixed2 2>&1 | tail -3 || { echo SMOKE FAILED; exit 1; }
[ -f $HJEPA_HOME/results/diag/startnoise_fourroom_smokeNs_pl.json ] || { echo SMOKE FAILED no file; exit 1; }
for e in fourroom ant; do p=""; [ $e = fourroom ] && p=fourroom_
  for a in l2o_rand_uni l2o_rand_uni_ts43 l2o_rand_uni_ts44 l2o_fixed2 l2o_fixed2_ts43 l2o_fixed2_ts44 l2o_rand_uni_nd_ts43 l2o_rand_uni_nd_ts44; do $PY $e ns__$p$a $p$a 2>&1 | grep -v "^done"; done; done; echo ALLDONE
