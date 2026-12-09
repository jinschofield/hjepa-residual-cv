#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/hjepa_vision_demo/%x_%j.out
# Dec 9 demo: (1) render check of the CPU AntMaze render against recorded frames; (2) a 20-step run of task 30 with the plain model and the hooks.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/hjepa_vision_demo; H=$HJEPA_HOME
# render check passed in job 26137032 (mean MAE 0.69, max 0.97)
A=l2o_fixed2_fd2; O=$D/runs/smoke_$A; rm -rf $O; export HJEPA_SHARD=30/50 HJEPA_WPLOG=$O/wplog HJEPA_WPLOG_ON=1
$P $D/run_demo.py $O/steplog.pt --config-name ant_l2_seg policy=$H/ckpts/ant/$A/seed42/${A}_object.ckpt seed=42 output.dir=$O eval.eval_budget=20 solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu 2>&1 | grep -v -i "warn\|deprecat" | tail -40 | cut -c1-300
$P - <<'PY'
import torch, glob
s = torch.load("/scratch/js16012/hjepa_vision_demo/runs/smoke_l2o_fixed2_fd2/steplog.pt", weights_only=False)
print("steps", len(s), "keys", {k: tuple(v.shape) for k, v in s[0].items()})
w = sorted(glob.glob("/scratch/js16012/hjepa_vision_demo/runs/smoke_l2o_fixed2_fd2/wplog/*.pt"))
r = torch.load(w[0], weights_only=False); print("wplog", w[0].split('/')[-1], len(r), "keys", list(r[0].keys()), "wall", tuple(r[0]['wall'].shape) if 'wall' in r[0] else None, "info", list(r[0]['info'].keys()))
PY
