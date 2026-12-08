#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=far_tasks_gen
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 5: far-goal task sets for Cube (validation episodes, pickup-centred windows of 40 and 80 steps) and FourRoom (generated tasks crossing 3 rooms; no dataset).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa HJEPA_MUJOCO_GL=osmesa
export LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
P=/scratch/js16012/envs/hjepa/bin/python; cd /scratch/js16012/H-JEPA_official/h_jepa
for off in 40 80; do o=assets/eval_trajs/ogbench/goal_offset_${off}_pickup_val.pt; [ -f $o ] || $P scripts/generate_dataset_eval_trajs.py --config-name cube_flat --dataset-name cube_single_expert_val --traj-sampling-mode cube_pickup_centered --goal-offset-steps $off --eval-budget $((off*3/2)) --seed 42 --output-path $o 2>&1 | grep -v -i warn | tail -5 | cut -c1-300; done
ls assets/eval_trajs/fourroom/ | grep -q cross3 || $P scripts/generate_fourroom_eval_tasks.py --data-config-path ../scripts/data/config/fourroom_tp35_d0to5.yaml --output-dir assets/eval_trajs/fourroom_far --output-stem fourroom_tp35 --cross-n-rooms 3 --max-steps 115 --num-episodes 50 --seed 42 2>&1 | grep -v -i warn | tail -6 | cut -c1-300
ls -la assets/eval_trajs/ogbench assets/eval_trajs/fourroom_far 2>&1 | cut -c1-140
$P - <<'PY'
import torch, glob
for f in sorted(glob.glob('assets/eval_trajs/ogbench/*.pt'))+sorted(glob.glob('assets/eval_trajs/fourroom_far/*_d1.pt'))+['assets/eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt']:
    d=torch.load(f,weights_only=False,map_location='cpu'); print(f, 'keys', [k for k in d if k!='data'][:12], 'tasks', len(d['data']), {k:d[k] for k in ('goal_offset_steps','eval_budget','dataset_name') if k in d})
PY
