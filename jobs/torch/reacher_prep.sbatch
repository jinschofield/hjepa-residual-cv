#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:55:00
#SBATCH --job-name=reacher_prep
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 PYTHONPATH=/scratch/js16012/H-JEPA_official:/scratch/js16012/H-JEPA_official/h_jepa
P=/scratch/js16012/envs/hjepa/bin/python; cd /scratch/js16012/H-JEPA_official/h_jepa
$P /scratch/js16012/tmp/bypass/reacher_prep.py || { echo "PREP_FAIL split"; exit 1; }
ls -la $HJEPA_HOME/reacher_*.h5
for gl in egl osmesa; do echo "== env check with MUJOCO_GL=$gl"; MUJOCO_GL=$gl PYOPENGL_PLATFORM=$gl LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH $P /scratch/js16012/tmp/bypass/reacher_prep.py --env 2>&1 | grep -v -i "warn\|deprecat" | tail -12 | cut -c1-400 && break; done
mkdir -p $HJEPA_HOME/eval_trajs/reacher; o=assets/eval_trajs/reacher/goal_offset_25_val.pt
$P scripts/generate_dataset_eval_trajs.py --config-name reacher_l2 --dataset-name reacher_val --output-path $o --num-episodes 50 --goal-offset-steps 25 --eval-budget 50 --seed 42 2>&1 | grep -v -i warn | tail -6 | cut -c1-300
ls -la $o $HJEPA_HOME/eval_trajs/reacher; echo "reacher_prep done"
