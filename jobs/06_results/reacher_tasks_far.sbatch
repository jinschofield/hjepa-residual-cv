#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --job-name=reacher_tasks_far
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 4: Reacher task sets at 50 and 100 steps from the validation episodes (same generator and seed as the 25-step set), then rebuild the Bursting bundle.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONPATH=/scratch/js16012/H-JEPA_official:/scratch/js16012/H-JEPA_official/h_jepa
export LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
P=/scratch/js16012/envs/hjepa/bin/python; cd /scratch/js16012/H-JEPA_official/h_jepa
for off in 50 100; do o=assets/eval_trajs/reacher/goal_offset_${off}_val.pt; [ -f $o ] || $P scripts/generate_dataset_eval_trajs.py --config-name reacher_l2 --dataset-name reacher_val --output-path $o --num-episodes 50 --goal-offset-steps $off --eval-budget $((2*off)) --seed 42 2>&1 | grep -v -i warn | tail -4 | cut -c1-300; done
ls -la $HJEPA_HOME/eval_trajs/reacher/
$P - <<'PY'
import torch
for off in (25,50,100):
    d=torch.load(f'/scratch/js16012/hjepa_home/eval_trajs/reacher/goal_offset_{off}_val.pt',weights_only=False,map_location='cpu'); print(off,'tasks',len(d['data']),'goal_offset',d.get('goal_offset_steps'),'start steps',list(d['start_steps'][:5]),'goal steps',list(d['goal_steps'][:5]))
PY
B=/scratch/js16012/burst_kit/reacher_bundle; cp $HJEPA_HOME/eval_trajs/reacher/goal_offset_*_val.pt $B/eval_trajs/reacher/
cd /scratch/js16012/burst_kit; mkdir -p burst_reacher/eval_trajs/reacher; cp -r reacher_bundle/jobs burst_reacher/; cp reacher_bundle/eval_trajs/reacher/*.pt burst_reacher/eval_trajs/reacher/; tar czf burst_reacher_chain.tar.gz burst_reacher && rm -rf burst_reacher; ls -la --block-size=K burst_reacher_chain.tar.gz; tar tzf burst_reacher_chain.tar.gz
