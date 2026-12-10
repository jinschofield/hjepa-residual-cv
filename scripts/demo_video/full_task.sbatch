#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/js16012/hjepa_vision_demo/%x_%j.out
# Dec 9 demo: one AntMaze task (TASK; rule in RULE_failure_task.md), one model, the normal evaluation (planner seed 42, budget 350) with the read-only hooks.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 LP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/hjepa_vision_demo; H=$HJEPA_HOME; A=${ARM:?}
O=$D/runs/task${TASK:?}_$A; mkdir -p $O; export HJEPA_SHARD=$TASK/50 HJEPA_WPLOG=$O/wplog HJEPA_WPLOG_ON=1
$P $D/run_demo.py $O/steplog.pt --config-name ant_l2_seg policy=$H/ckpts/ant/$A/seed42/${A}_object.ckpt seed=42 output.dir=$O solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu 2>&1 | grep -v -i "warn\|deprecat" | grep -E "hooked|policy call number|success_rate|steplog|rror|Trace" | cut -c1-250
$P - <<PY
import torch, glob
s = torch.load("$O/steplog.pt", weights_only=False); print("steps", len(s), "keys", {k: getattr(v, "shape", v) for k, v in s[0].items()}, "last", {k: s[-1][k] for k in ("terminated", "truncated")})
w = sorted(glob.glob("$O/wplog/*.pt")); r = torch.load(w[-1], weights_only=False); print("wplog", len(r), "wall", tuple(r[0]["wall"].shape) if "wall" in r[0] else None)
PY
