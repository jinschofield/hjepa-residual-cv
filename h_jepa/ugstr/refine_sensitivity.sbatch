#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/tmp PYTHONUNBUFFERED=1; H=$HJEPA_HOME; cd /scratch/js16012/H-JEPA_official/h_jepa
if [ "$ENV" = ant ]; then CK=$H/ckpts/ant/l2o_rand_uni/seed42/l2o_rand_uni_object.ckpt; CA=$H/l3cache/l1_train.pt; else CK=$H/ckpts/pusht/pusht_l2o_rand_uni/seed42/pusht_l2o_rand_uni_object.ckpt; CA=$H/l3cache/pusht_l1_train.pt; fi
/scratch/js16012/envs/hjepa/bin/python ugstr/refine_sensitivity.py --ckpt $CK --cache $CA --out $H/ugstr/refine_$ENV --shard ${SHARD:?} --nshards ${NSHARDS:-4} --K ${K:-8} ${EXTRA:-} 2>&1 | grep -v -i "deprecat"
