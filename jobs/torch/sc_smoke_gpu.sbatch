#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --job-name=sc_smoke_gpu
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 1: OGBench Scene smoke test with rendering (needs a GPU node). Renders recorded states of the validation file with
# swm/OGBScene-v0 and compares them with the stored 64x64 frames (mean absolute pixel difference, 0-255 scale); renders the start and
# the goal of the tasks in the two task files (writes a task file first if it is missing); runs the evaluator path with rendering
# on 8 tasks (replay of the recorded actions, then random actions); saves PNG sheets under /scratch/js16012/tmp/bypass/sc_smoke/.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
export XLA_PYTHON_CLIENT_PREALLOCATE=false HYDRA_FULL_ERROR=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
PY=/scratch/js16012/envs/hjepa/bin/python; B=/scratch/js16012/tmp/bypass; C=$B/sc_checks.py; S=$B/sc_smoke
R=/scratch/js16012/H-JEPA_official; T=$R/h_jepa/assets/eval_trajs/scene
F="warn\|deprecat"
cd $R/h_jepa; rm -rf $S; mkdir -p $S
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID host $(hostname) $(date)"
if ! $PY $C probe 2>&1 | tail -3 | cut -c1-400 | grep EGL_PROBE_OK; then
  echo "EGL probe failed with MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID; retrying without it"; unset MUJOCO_EGL_DEVICE_ID
  $PY $C probe 2>&1 | tail -8 | cut -c1-400
fi
SECONDS=0; echo "===== render"
$PY $C render $S 2>&1 | tr '\r' '\n' | grep -v -i "$F" | cut -c1-1800; echo "stage render exit ${PIPESTATUS[0]} in ${SECONDS}s"
for spec in 20:30 80:120; do K=${spec%:*}; BUD=${spec#*:}; f=$T/goal_offset_${K}_val.pt; SECONDS=0; echo "===== task file K=$K budget=$BUD"
  if [ -f $f ]; then echo "task file exists, kept: $(ls -la $f)"; else
    $PY scripts/generate_scene_eval_trajs.py --config-name scene_flat --output-path $f --goal-offset-steps $K --eval-budget $BUD 2>&1 | tr '\r' '\n' | grep -v -i "$F" | tail -30 | cut -c1-1800
    echo "generate K=$K exit ${PIPESTATUS[0]} in ${SECONDS}s"
  fi
  [ -f $f ] || { echo "TASKFILE_MISSING $f"; continue; }
  SECONDS=0; $PY $C taskrender $f $S 2>&1 | tr '\r' '\n' | grep -v -i "$F" | cut -c1-1800; echo "stage taskrender K=$K exit ${PIPESTATUS[0]} in ${SECONDS}s"
done
f=$T/goal_offset_20_val.pt
if [ -f $f ]; then SECONDS=0; echo "===== evaluator path with rendering, 8 tasks"
  $PY $C world $f real 8 2>&1 | tr '\r' '\n' | grep -v -i "$F" | grep "WORLD\|rror\|Traceback\|CHECK_FAIL\|  File\|assert" | cut -c1-1800; echo "stage world exit ${PIPESTATUS[0]} in ${SECONDS}s"
fi
# Stricter task files (new, not used by the configs): the change is not complete before the middle of the chunk in the recorded data.
# The CPU test (job 25305119) found that random actions solve 3/50 (K=20) and 2/50 (K=80) of the plain tasks.
for spec in 20:30:10 80:120:40; do K=${spec%%:*}; r=${spec#*:}; BUD=${r%:*}; N=${r#*:}; f=$T/goal_offset_${K}_late_val.pt; SECONDS=0; echo "===== late task file K=$K budget=$BUD min-first-success-step=$N"
  if [ -f $f ]; then echo "task file exists, kept: $(ls -la $f)"; else
    $PY scripts/generate_scene_eval_trajs.py --config-name scene_flat --output-path $f --goal-offset-steps $K --eval-budget $BUD --min-first-success-step $N 2>&1 | tr '\r' '\n' | grep -v -i "$F" | tail -30 | cut -c1-1800
    echo "generate late K=$K exit ${PIPESTATUS[0]} in ${SECONDS}s"
  fi
  [ -f $f ] || { echo "TASKFILE_MISSING $f"; continue; }
  SECONDS=0; $PY $C tasks $f 2>&1 | tr '\r' '\n' | grep -v -i "$F" | cut -c1-1800; echo "stage tasks late K=$K exit ${PIPESTATUS[0]} in ${SECONDS}s"
  SECONDS=0; $PY $C taskrender $f $S 2>&1 | tr '\r' '\n' | grep -v -i "$F" | cut -c1-1800; echo "stage taskrender late K=$K exit ${PIPESTATUS[0]} in ${SECONDS}s"
  SECONDS=0; $PY $C world $f stub 2>&1 | tr '\r' '\n' | grep -v -i "$F" | grep "WORLD\|rror\|Traceback\|CHECK_FAIL\|  File\|assert" | cut -c1-1800; echo "stage world (stub renderer) late K=$K exit ${PIPESTATUS[0]} in ${SECONDS}s"
done
ls -la $S $T; echo "done $(date)"
