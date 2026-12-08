#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=as_cpu_test
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: AntSoccer logic test on a CPU node, no rendering. Stage 1: ob_type='states' (experts load, environment steps, ball moves).
# Stage 2: the full recording path with a stub renderer that returns black frames (HDF5 keys and action alignment).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= HYDRA_FULL_ERROR=1 JAX_PLATFORMS=cpu
PY=/scratch/js16012/envs/hjepa/bin/python
B=/scratch/js16012/tmp/bypass; OUT=$B/as_cpu_test; rm -rf $OUT; mkdir -p $OUT
cd /scratch/js16012/H-JEPA_official
echo "== stage 0: imports without GL libraries"; GL=none
for gl in disable off unset; do
  if [ $gl = unset ]; then unset MUJOCO_GL PYOPENGL_PLATFORM; else export MUJOCO_GL=$gl; fi
  if $PY -c "import mujoco, dm_control.mjcf, ogbench, gymnasium, stable_worldmodel; from stable_worldmodel.envs.ogbench import AntSoccerEnv, AntSoccerExplorePolicy; print('versions: mujoco', mujoco.__version__, 'gymnasium', gymnasium.__version__)" > $OUT/import_$gl.txt 2>&1; then
    GL=$gl; echo "IMPORT_OK with MUJOCO_GL=$gl"; tail -1 $OUT/import_$gl.txt; break
  else echo "IMPORT_FAIL with MUJOCO_GL=$gl"; tail -6 $OUT/import_$gl.txt | cut -c1-400; fi
done
[ $GL = none ] && { echo "no import setting works; stopping"; exit 1; }
echo "== stage 1: logic test, ob_type=states"; SECONDS=0
$PY $B/as_cpu_logic.py 2>&1 | tr '\r' '\n' | grep -v -i "warn\|deprecat" | cut -c1-900
echo "stage 1 exit ${PIPESTATUS[0]} in ${SECONDS}s"
echo "== stage 2: full recording path with a stub renderer"
for t in stitch navigate; do SECONDS=0
  $PY $B/as_cpu_pipeline.py as_smoke_$t $OUT 2>&1 | tr '\r' '\n' | grep -v -i "warn\|deprecat\|Recording:" | tail -45 | cut -c1-1500
  echo "stage 2 $t exit ${PIPESTATUS[0]} in ${SECONDS}s"
done
ls -la $OUT
