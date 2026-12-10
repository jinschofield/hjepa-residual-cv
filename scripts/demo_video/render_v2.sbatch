#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/hjepa_vision_demo/%x_%j.out
# Dec 9: slide 1 video v2. Plain (from the sweep) and residual on the task chosen by RULE_failure_task.md, with the two failure moments frozen and labelled.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
export DEMO_MOMENTS=/scratch/js16012/hjepa_vision_demo/scan/choice.json DEMO_FPS=18 DEMO_FREEZE=36 DEMO_HOLD=18 DEMO_Z=2.4
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/hjepa_vision_demo; K=$HJEPA_HOME/ckpts/ant; T=${TASK:?}
$P $D/failure_scan.py --single $D/runs/task${T}_l2o_fact_fixed2_resid_fd2 $K/l2o_fact_fixed2_resid_fd2/seed42/pos_probe.pt $T 2>&1 | grep -E "SINGLE|Error|Trace"
$P $D/failure_scan.py --single $D/scan/task${T}_plain $K/l2o_fixed2_fd2/seed42/pos_probe.pt $T 2>&1 | grep -E "SINGLE|Error|Trace"
$P $D/render_video.py $T $D/video_v2 l2o_fixed2_fd2 $D/scan/task${T}_plain $K/l2o_fixed2_fd2/seed42/pos_probe.pt l2o_fact_fixed2_resid_fd2 $D/runs/task${T}_l2o_fact_fixed2_resid_fd2 $K/l2o_fact_fixed2_resid_fd2/seed42/pos_probe.pt 2>&1 | grep -v -E "Exception ignored|osmesa/__init__|renderer.py|TypeError: 'NoneType'|^Traceback \(most recent call last\):$|GLContext|Renderer.__del__|warn"
