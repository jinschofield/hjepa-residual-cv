#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --job-name=lewam_smoke
#SBATCH --output=/scratch/js16012/baselines/lewam_port/logs/%x_%j.out
# CPU smoke test of the LeWAM port. No GPU, no real training (4 steps at batch 8, then 6 timed steps).
set -uo pipefail
PORT=/scratch/js16012/baselines/lewam_port
REPO=/scratch/js16012/baselines/lewam
PY=/scratch/js16012/baselines/lewam_env/bin/python
export STABLEWM_HOME=$PORT/swm_home          # a new folder: the existing stablewm_home is not touched
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
export TMPDIR=/scratch/js16012/tmp
export HF_HOME=/scratch/js16012/hf_home
mkdir -p "$STABLEWM_HOME" "$PORT/smoke_run"
cd "$PORT/smoke_run" || exit 1
TRAIN=/scratch/js16012/hjepa_home/pusht_expert_train.h5      # training trajectories only (no held-out data)
TASKS=/scratch/js16012/hjepa_home/eval_trajs/pusht/goal_offset_75_val.pt

echo "== A: their trainer, unchanged, on our Push-T training file =="
t0=$(date +%s)
$PY -W ignore "$REPO/scripts/train_lewam.py" --config-name gr \
    dataset_path="$TRAIN" run_name=smoke_pusht resume=false \
    data.source=h5 data.load_in_ram=false data.num_workers=0 \
    train.batch_size=8 train.steps_per_epoch=4 train.epochs=1 train.warmup_epochs=1 \
    hydra.run.dir="$PORT/smoke_run/hydra"
rcA=$?
echo "rc_A=$rcA elapsed_A=$(( $(date +%s) - t0 ))s"
ls -la "$STABLEWM_HOME/checkpoints/smoke_pusht" 2>/dev/null

echo "== B: forward pass, timed steps, timed planning, task-file structure =="
t0=$(date +%s)
$PY -W ignore "$PORT/smoke_extra.py" "$STABLEWM_HOME/checkpoints/smoke_pusht" "$TRAIN" "$TASKS"
rcB=$?
echo "rc_B=$rcB elapsed_B=$(( $(date +%s) - t0 ))s"
echo "SMOKE rc_A=$rcA rc_B=$rcB"
