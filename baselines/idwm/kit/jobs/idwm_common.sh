# Dec 10. Sourced by every ID-WM job and script on Cloud Bursting (same paths as on Torch). CV account only.
export S=/scratch/js16012 HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp HF_HOME=/scratch/js16012/hf_home HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 PATH=/scratch/js16012/bin:/opt/slurm/bin:$PATH
export H=$HJEPA_HOME HJEPA_REPO=/scratch/js16012/H-JEPA_official
P=${P:-$S/envs/hjepa/bin/python}; R=$HJEPA_REPO; I=$S/baselines/idwm              # I = this code base
W=${IDWM_WORK:-$S/idwm_work}                                                      # all ID-WM outputs (latents, models, evaluations)
VAE=${IDWM_VAE:-$S/hf_models/sd-vae-ft-ema}                                       # config.json + diffusion_pytorch_model.safetensors
REF75=$R/h_jepa/assets/eval_trajs/pusht/goal_offset_75_val.pt                     # the H-JEPA Push-T task file (50 tasks, validation split)
TASKS=$W/tasks                                                                    # goal_offset_{25,50}_val.pt made by the smoke job (same sampler)
TRAINH5=$H/pusht_expert_train.h5; TRAINBYTES=46326087680; VALH5=$H/pusht_expert_val.h5
mkdir -p $TMPDIR $W/logs 2>/dev/null
stage() { echo; echo "=== $(date '+%F %T') $*"; }
taskfile() { [ "$1" = 75 ] && echo $REF75 || echo $TASKS/goal_offset_$1_val.pt; }
gpu_log() { while true; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader >> $1 2>/dev/null; sleep 600; done; }
