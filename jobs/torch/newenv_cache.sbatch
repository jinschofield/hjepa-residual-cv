#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=l40s_public,a100_cds,h200_cds,h200_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 1: level-1 latent caches (validation and training) of a new environment's base model, for the top-level trainings.  ENVN.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
cd /scratch/js16012/H-JEPA_official/h_jepa; P=/scratch/js16012/envs/hjepa/bin/python; E=${ENVN:?}; CK=$HJEPA_HOME/ckpts/$E/${E}_hjepa_l2/seed42/${E}_hjepa_l2_object.ckpt
[ -f $HJEPA_HOME/ckpts/$E/${E}_hjepa_l2/seed42/DONE ] || { echo "base model not finished"; exit 5; }
for sp in val train; do o=$HJEPA_HOME/l3cache/${E}_l1_$sp.pt; [ -f $o ] || $P l3_cache.py --split $sp --pretrained $CK --config ${E}_hjepa_l2 --level 1 --out $o 2>&1 | grep -v -i warn | tail -3; done
ls -la $HJEPA_HOME/l3cache/${E}_l1_val.pt $HJEPA_HOME/l3cache/${E}_l1_train.pt && echo "rc=0 cache done"
