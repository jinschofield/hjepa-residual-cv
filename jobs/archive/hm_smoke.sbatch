#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: HumanoidMaze smoke test on a CPU node: load the OGBench humanoid expert, step 2 environments, render 64x64, record 4 short episodes.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/H-JEPA_official/scripts/data; rm -rf /scratch/js16012/tmp/bypass/hm_smoke
for gl in egl osmesa; do echo "== MUJOCO_GL=$gl"; SECONDS=0
  MUJOCO_GL=$gl PYOPENGL_PLATFORM=$gl /scratch/js16012/envs/hjepa/bin/python collect_humanoidmaze.py --config-name hm_smoke hydra.run.dir=/scratch/js16012/tmp/bypass/hm_smoke/hydra_$gl 2>&1 | grep -v -i "warn\\|deprecat" | tail -12 | cut -c1-400
  if ls /scratch/js16012/tmp/bypass/hm_smoke/hm_smoke.h5 >/dev/null 2>&1; then echo "SMOKE_OK $gl in ${SECONDS}s"; /scratch/js16012/envs/hjepa/bin/python -c "
import h5py;f=h5py.File('/scratch/js16012/tmp/bypass/hm_smoke/hm_smoke.h5');print({k:(f[k].shape,str(f[k].dtype)) for k in f.keys()})"; break; else echo "SMOKE_FAIL $gl"; fi
done
