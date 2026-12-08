#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --job-name=reacher_envcheck
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 3: check the ported Reacher environment on a node that can render: recorded state -> render vs recorded frame, replay of recorded actions, success test.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=/scratch/js16012/H-JEPA_official:/scratch/js16012/H-JEPA_official/h_jepa
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
/scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/reacher_prep.py --env 2>&1 | grep -v -i "warn\|deprecat" | tail -15 | cut -c1-500
