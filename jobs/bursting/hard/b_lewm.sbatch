#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --job-name=tr_reacher_lewm
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 6: single-level Reacher lower level (LeWM), ordinary or residual (EXTRA), EPOCHS epochs (default 4), batch 64 (the 40 GB A100). Resumable.
# The job starts training within about a minute, so the 20-minute low-utilisation rule is not triggered while it runs.
source /scratch/js16012/burst_reacher/jobs/common.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
NAME=${NAME:?}; D=$HJEPA_HOME/ckpts/reacher/$NAME/seed42; [ -f $D/DONE ] && { echo "already finished"; exit 0; }
stage "node $(cat /proc/sys/kernel/hostname)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
$P -c "import torch; print('cuda', torch.cuda.is_available(), torch.version.cuda, torch.cuda.get_device_name(0))" || { echo "GPU_FAIL"; exit 1; }
stage "GPU render check (EGL) against recorded frames; informative only, training does not render"
( cd $R/h_jepa; PYTHONPATH=$R:$R/h_jepa timeout 300 $P $K/jobs/reacher_prep.py --env 2>&1 | grep -E "RENDER|REPLAY|TERMINATES|Error" | cut -c1-300 ) || echo "EGL check did not pass (software rendering is the fallback for evaluations)"
stage "training"; cd $R/h_jepa; SECONDS=0
$P main_hjepa.py --config-name reacher_lewm output_model_name=$NAME trainer.max_epochs=${EPOCHS:-4} loader.batch_size=64 ${EXTRA:-} seed=42 planning_eval.enabled=false final_probing_decoding_eval.enabled=false ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -v "^\s*$"
rc=${PIPESTATUS[0]}; echo "rc=$rc elapsed=${SECONDS}s"
[ $rc -eq 0 ] && ls $D/*_object.ckpt >/dev/null 2>&1 && echo "$(date) rc=0" > $D/DONE
exit $rc
