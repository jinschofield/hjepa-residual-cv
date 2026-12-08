#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=sc_cpu_test
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 1: OGBench Scene evaluation environment (swm/OGBScene-v0), everything that does not render, on a CPU node.
# h5 statistics; environment with state observations; replay of recorded actions from recorded states (how close is the next state?);
# the success test on (start, goal) pairs and at the tolerance; the two task files; open-loop replay of every task;
# the full evaluator path (World.evaluate_from_dataset with the callables of scene_flat.yaml) with a stub renderer that returns black frames.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= HYDRA_FULL_ERROR=1 JAX_PLATFORMS=cpu
export MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
PY=/scratch/js16012/envs/hjepa/bin/python; B=/scratch/js16012/tmp/bypass; C=$B/sc_checks.py
R=/scratch/js16012/H-JEPA_official; T=$R/h_jepa/assets/eval_trajs/scene
F="warn\|deprecat"
cd $R/h_jepa; echo "host $(hostname) $(date)"
for s in h5 env replay success cubefile; do SECONDS=0; echo "===== $s"
  $PY $C $s 2>&1 | tr '\r' '\n' | grep -v -i "$F" | cut -c1-1800
  echo "stage $s exit ${PIPESTATUS[0]} in ${SECONDS}s"
done
for spec in 20:30 80:120; do K=${spec%:*}; BUD=${spec#*:}; f=$T/goal_offset_${K}_val.pt; SECONDS=0; echo "===== task file K=$K budget=$BUD"
  if [ -f $f ]; then echo "exists, not overwritten: $f"; else
    $PY scripts/generate_scene_eval_trajs.py --config-name scene_flat --output-path $f --goal-offset-steps $K --eval-budget $BUD 2>&1 | tr '\r' '\n' | grep -v -i "$F" | tail -30 | cut -c1-1800
    echo "generate K=$K exit ${PIPESTATUS[0]} in ${SECONDS}s"
  fi
  [ -f $f ] || { echo "TASKFILE_MISSING $f"; continue; }
  SECONDS=0; $PY $C tasks $f 2>&1 | tr '\r' '\n' | grep -v -i "$F" | cut -c1-1800; echo "stage tasks K=$K exit ${PIPESTATUS[0]} in ${SECONDS}s"
  SECONDS=0; $PY $C world $f stub 2>&1 | tr '\r' '\n' | grep -v -i "$F" | grep "WORLD\|rror\|Traceback\|CHECK_FAIL\|  File\|assert" | cut -c1-1800; echo "stage world K=$K exit ${PIPESTATUS[0]} in ${SECONDS}s"
done
ls -la $T; echo "done $(date)"
