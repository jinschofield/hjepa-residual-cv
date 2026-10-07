#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --job-name=hjepa_official_eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Official planning evaluation.  POLICY=<ckpt path or run dir>  EVALCFG=<config/eval name>  OUTDIR=<results dir>  SEED=<planner seed>
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}   # shared nodes: render on the GPU Slurm gave us, not EGL device 0
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0
/scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:?} policy=${POLICY:?} seed=${SEED:-42} output.dir=${OUTDIR:?} ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|tasks |rror|Traceback|metrics|policy call number: 1$"
rc=${PIPESTATUS[0]}; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
