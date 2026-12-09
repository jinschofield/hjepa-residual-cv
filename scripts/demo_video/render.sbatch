#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/hjepa_vision_demo/%x_%j.out
# Dec 9 demo: render the side-by-side video from the two task-30 rollouts (CPU, OSMesa).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
D=/scratch/js16012/hjepa_vision_demo; K=/scratch/js16012/hjepa_home/ckpts/ant
/scratch/js16012/envs/hjepa/bin/python $D/render_video.py ${TASK:-30} $D/video l2o_fixed2_fd2 $D/runs/task30_l2o_fixed2_fd2 $K/l2o_fixed2/seed42/pos_probe.pt l2o_fact_fixed2_resid_fd2 ${RRUN:-$D/runs/task30_l2o_fact_fixed2_resid_fd2} $K/l2o_fact_fixed2_resid/seed42/pos_probe.pt 2>&1 | grep -v -E "Exception ignored|osmesa/__init__|renderer.py|TypeError: 'NoneType'|^Traceback \(most recent call last\):$|GLContext|Renderer.__del__|warn"
