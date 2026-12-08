#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 1: HumanoidMaze evaluation tasks: start and goal cells d grid cells apart, reached by the OGBench humanoid expert (as for AntMaze, where d = 3).
# d = 1, 2, 3 so that the floor can be avoided.  Rendering needs a GPU node.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
cd /scratch/js16012/H-JEPA_official/h_jepa; rc=0
for spec in 1:200 2:350 3:500; do d=${spec%:*}; b=${spec#*:}; o=assets/eval_trajs/humanoid/expert_grid_d${d}_n50.pt; [ -f $o ] && { echo "have $o"; continue; }; SECONDS=0
  /scratch/js16012/envs/hjepa/bin/python scripts/generate_maze_expert_grid_eval_tasks.py --config-name humanoid_flat --output-path $o --d-low $d --d-high $d --num-episodes 50 --rollout-budget $b --seed 42 2>&1 | grep -v -i "warn\|deprecat" | tail -6 | cut -c1-300
  [ -f $o ] && echo "TASKS_OK d=$d budget=$b in ${SECONDS}s" || { echo "TASKS_FAIL d=$d"; rc=1; }
done
/scratch/js16012/envs/hjepa/bin/python - <<'P'
import torch, glob, numpy as np
for f in sorted(glob.glob('assets/eval_trajs/humanoid/*.pt')):
    d=torch.load(f, map_location='cpu', weights_only=False); ep=d['data']; L=[len(np.asarray(t['xy'])) for t in ep]; mv=[float(np.linalg.norm(np.asarray(t['xy'])[-1]-np.asarray(t['xy'])[0])) for t in ep]
    print(f.split('/')[-1],'tasks',len(ep),'steps min/median/max',min(L),int(np.median(L)),max(L),'| start-to-goal distance median %.2f'%np.median(mv),'| keys',list(ep[0].keys())[:12])
P
exit $rc
