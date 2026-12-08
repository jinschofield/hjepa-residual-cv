#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --job-name=as_smoke_gpu
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: image AntSoccer smoke test (rendering needs a GPU node): ant and antball experts load, 2 environments, 64x64, 4 episodes of 201 steps,
# stitch and navigate; prints the h5 keys and shapes, the time per step, how far the ball moved per episode, whether the ball is visible in the
# frames, and saves sample frames as PNG under /scratch/js16012/tmp/bypass/as_smoke/.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
export XLA_PYTHON_CLIENT_PREALLOCATE=false HYDRA_FULL_ERROR=1
PY=/scratch/js16012/envs/hjepa/bin/python; B=/scratch/js16012/tmp/bypass; S=$B/as_smoke
cd /scratch/js16012/H-JEPA_official/scripts/data; rm -rf $S; mkdir -p $S
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID host $(hostname)"
if ! $PY $B/as_smoke_inspect.py probe 2>&1 | tail -3 | cut -c1-400 | grep EGL_PROBE_OK; then
  echo "EGL probe failed with MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID; retrying without it"; unset MUJOCO_EGL_DEVICE_ID
  $PY $B/as_smoke_inspect.py probe 2>&1 | tail -8 | cut -c1-400
fi
for t in stitch navigate; do SECONDS=0; echo "===== $t"
  $PY collect_antsoccer.py --config-name as_smoke_$t hydra.run.dir=$S/hydra_$t 2>&1 | tr '\r' '\n' | grep -v -i "warn\|deprecat\|Recording:" | tail -25 | cut -c1-600
  f=$S/as_smoke_$t.h5
  if [ -f $f ]; then echo "SMOKE_OK $t in ${SECONDS}s"; $PY $B/as_smoke_inspect.py dataset $f 2>&1 | grep -v -i "warn\|deprecat" | cut -c1-1500
  else echo "SMOKE_FAIL $t"; fi
done
echo "===== extras"
$PY $B/as_smoke_inspect.py extras $S 2>&1 | grep -v -i "warn\|deprecat" | cut -c1-1500
ls -la $S | head -60
