#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --job-name=far_tasks_gen2
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa HJEPA_MUJOCO_GL=osmesa
export LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
P=/scratch/js16012/envs/hjepa/bin/python; cd /scratch/js16012/H-JEPA_official/h_jepa
for off in 60; do o=assets/eval_trajs/ogbench/goal_offset_${off}_pickup_val.pt; [ -f $o ] || $P scripts/generate_dataset_eval_trajs.py --config-name cube_flat --dataset-name cube_single_expert_val --traj-sampling-mode cube_pickup_centered --goal-offset-steps $off --eval-budget $((off*3/2)) --seed 42 --output-path $o 2>&1 | grep -v -i warn | tail -3 | cut -c1-300; done
$P - <<'PY'
import torch, glob, numpy as np
for f in sorted(glob.glob('assets/eval_trajs/ogbench/*.pt')):
    d=torch.load(f,weights_only=False,map_location='cpu'); ep=d['data']; print(f, 'tasks', len(ep), 'rows', len(np.asarray(ep[0]['action'])), 'distinct episodes', len(set(int(np.asarray(t['episode_idx']).reshape(-1)[0]) for t in ep)), {k:d[k] for k in d if k!='data' and not hasattr(d[k],'shape')})
PY
