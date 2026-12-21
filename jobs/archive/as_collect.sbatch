#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --job-name=as_collect
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 3: image AntSoccer (arena) data, the upstream OGBench recipes at 64x64 with the 'back' camera: stitch 5000 x 201 and navigate 1000 x 1001 for
# training, 500 and 100 episodes for validation. Four collectors share one GPU (rendering only). Re-running resumes an interrupted collection.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*} XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.1 HYDRA_FULL_ERROR=1
PY=/scratch/js16012/envs/hjepa/bin/python; L=/scratch/js16012/H-JEPA_official/logs
cd /scratch/js16012/H-JEPA_official/scripts/data
if ! $PY /scratch/js16012/tmp/bypass/as_smoke_inspect.py probe 2>&1 | tail -3 | grep -q EGL_PROBE_OK; then unset MUJOCO_EGL_DEVICE_ID; fi
pids=()
for n in stitch_train navigate_train stitch_val navigate_val; do
  $PY collect_antsoccer.py --config-name visual_antsoccer_arena_$n cache_dir=$HJEPA_HOME hydra.run.dir=$TMPDIR/hydra_as_$n > $L/as_collect_${n}_$SLURM_JOB_ID.log 2>&1 & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
for n in stitch_train navigate_train stitch_val navigate_val; do tail -c 300 $L/as_collect_${n}_$SLURM_JOB_ID.log | tr '\r' '\n' | tail -2; done
ls -la $HJEPA_HOME/visual_antsoccer_arena_*; echo "as_collect rc=$rc"; exit $rc
