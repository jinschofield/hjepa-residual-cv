# Sourced by every Bursting job. Same folder layout as on Torch, so configs and scripts run unchanged.
export S=/scratch/js16012 HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp HF_HOME=/scratch/js16012/hf_home HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 UV_CACHE_DIR=/scratch/js16012/uv_cache UV_PYTHON_INSTALL_DIR=/scratch/js16012/uv_python
export PATH=/scratch/js16012/bin:/opt/slurm/bin:$PATH
P=$S/envs/hjepa/bin/python; R=$S/H-JEPA_official; K=$S/burst_reacher
mkdir -p $TMPDIR $HJEPA_HOME $R/logs 2>/dev/null
stage() { echo; echo "=== $(date '+%F %T') $*"; }
