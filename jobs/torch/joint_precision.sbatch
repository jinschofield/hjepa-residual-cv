#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 25: precision of the best action for a JOINTLY trained two-level model, on its own level-1 validation latents.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
cd /scratch/js16012/H-JEPA_official/h_jepa; H=$HJEPA_HOME; D=$H/ckpts/${ENVN:?}/${ARM:?}/seed42; C=$H/l3cache/joint_${ARM}_l1_val.pt
[ -f $C ] || /scratch/js16012/envs/hjepa/bin/python l3_cache.py --split val --level 1 --pretrained $D/${ARM}_object.ckpt --config $D/config.yaml --out $C 2>&1 | grep -v -i warn | tail -5
BP_CACHE=$C BP_OUT=bypass_joint.json BP_N=64 BP_GRID=7 /scratch/js16012/envs/hjepa/bin/python diag_bypass.py $ENVN $ARM 2>&1 | grep -v -i warn | tail -3; echo "rc=$? done"
