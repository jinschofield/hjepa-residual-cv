#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/H-JEPA_official/h_jepa
for e in ant fourroom pusht cube; do p=${e}_; [ $e = ant ] && p=
  arms=""; for a in l2o_rand_uni l2o_rand_uni_ts43 l2o_rand_uni_ts44 l2o_rand_uni_nd l2o_rand_uni_nd_ts43 l2o_rand_uni_nd_ts44 l2o_geo0.5_nd l2o_geo0.5_nd_ts43 l2o_geo0.5_nd_ts44 l2o_rand_peak l2o_score_random; do arms="$arms $p$a"; done
  /scratch/js16012/envs/hjepa/bin/python diag_durmech.py $e $arms 2>&1 | grep -v -i warn | grep -E "ERR|saved|skip|Trace|Error" | cut -c1-900
done
