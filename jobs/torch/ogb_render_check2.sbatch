#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=ogb_render_check
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONPATH=/scratch/js16012/H-JEPA_official:/scratch/js16012/H-JEPA_official/h_jepa
export LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
cd /scratch/js16012/H-JEPA_official/h_jepa
/scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/ogb_render_check2.py 2>&1 | grep -v -i "warn\|deprecat" | grep -aE "^==|RENDER|CHECK_FAIL|Error|error|File \"/scratch/js16012/(tmp|H-JEPA)" | cut -c1-500
