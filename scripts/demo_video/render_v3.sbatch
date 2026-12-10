#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/hjepa_vision_demo/%x_%j.out
# Dec 9: slide 1 video v3 (short, following camera, growing trails). TASK, optional V3_MOMENT.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/hjepa_vision_demo; K=$HJEPA_HOME/ckpts/ant; T=${TASK:?}; TT=$(printf %02d $T)
$P $D/render_v3.py $T $D/video_v3 ${PRUN:?} $K/l2o_fixed2_fd2/seed42/pos_probe.pt ${RRUN:?} $K/l2o_fact_fixed2_resid_fd2/seed42/pos_probe.pt 2>&1 | grep -v -E "Exception ignored|osmesa/__init__|renderer.py|TypeError: .NoneType.|GLContext|Renderer.__del__|warn"
