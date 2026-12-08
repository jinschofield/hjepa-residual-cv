#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=oodp_smoke
#SBATCH --output=/scratch/js16012/tmp/ood_pieces/logs/%x_%j.out
# Dec 8: CPU smoke test for the OOD task sets: 2 tasks per generator into a scratch folder, plus the AntMaze render check. No model loaded.
source /scratch/js16012/tmp/ood_pieces/common.sh; S=$B/smoke_out; rm -rf $S; mkdir -p $S; t0=$SECONDS
$P $B/render_check.py 2>&1 | grep -v -i "warn\|deprecat" | tail -16 | cut -c1-400; echo "render check rc=${PIPESTATUS[0]} t=$((SECONDS-t0))s"; t0=$SECONDS
$P scripts/generate_maze_expert_grid_eval_tasks.py --config-name ant_flat --output-path $S/ant_cells9_n2.pt --d-low 9 --d-high 9 --num-episodes 2 --rollout-budget 500 --seed 42 2>&1 | grep -v -i "warn\|deprecat" | tail -6 | cut -c1-300; echo "ant gen rc=${PIPESTATUS[0]} t=$((SECONDS-t0))s"; t0=$SECONDS
$P scripts/generate_fourroom_eval_tasks.py --data-config-path ../scripts/data/config/fourroom_tp35_d0to5.yaml --output-dir $S --output-stem fourroom_tp35 --cross-n-rooms 1 --max-steps 35 --num-episodes 2 --seed 42 2>&1 | grep -v -i "warn\|deprecat" | tr '\r' '\n' | tail -9 | cut -c1-300; echo "fourroom gen rc=${PIPESTATUS[0]} t=$((SECONDS-t0))s"
ls -la $S | cut -c1-140
[ -f $S/ant_cells9_n2.pt ] && [ -f $S/fourroom_tp35_cross1_goal35_n2_d1.pt ] && echo SMOKE_OK || echo SMOKE_FAIL
