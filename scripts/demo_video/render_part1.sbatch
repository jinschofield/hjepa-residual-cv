#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/hjepa_vision_demo/%x_%j.out
# Dec 9: demo v4 part 1 (task 35, plain, imagined move through the wall).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
D=/scratch/js16012/hjepa_vision_demo
/scratch/js16012/envs/hjepa/bin/python $D/render_part1.py $D/runs/sweep_valid/t35 $HJEPA_HOME/ckpts/ant/l2o_fixed2_fd2/seed42/pos_probe.pt $D/scan/choice.json $D/video_v4/part1.mp4 2>&1 | grep -E "ffmpeg rc|rror|Trace" | grep -v "NoneType\|__del__"
