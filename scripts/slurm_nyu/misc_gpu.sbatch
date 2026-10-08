#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --job-name=hjepa_misc
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# One-off GPU job: CMD="<command line>" run inside h_jepa with the project environment.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0
eval "${CMD:?}"; rc=$?; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
