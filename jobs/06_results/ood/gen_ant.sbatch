#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=oodp_ant
#SBATCH --output=/scratch/js16012/tmp/ood_pieces/logs/%x_%j.out
# Dec 8: AntMaze task sets with the goal exactly 6 and 9 maze cells from the start (the standard set is 3; 5 and 7 exist from Dec 1).
# Same generator, config, seed and options as ant_far_tasks.sbatch; expert rollout budget 60 steps per cell + 20 as there (5:260, 7:380). One distance per job (DSPEC=6:320 or 9:500) to stay under 30 minutes.
source /scratch/js16012/tmp/ood_pieces/common.sh; rc=0
for spec in ${DSPEC:?}; do d=${spec%:*}; b=${spec#*:}; o=$O/ant_cells${d}_n50.pt; [ -f $o ] && { echo "have $o"; continue; }
  $P scripts/generate_maze_expert_grid_eval_tasks.py --config-name ant_flat --output-path $o --d-low $d --d-high $d --num-episodes 50 --rollout-budget $b --seed 42 2>&1 | grep -v -i "warn\|deprecat" | tail -5 | cut -c1-300
  [ -f $o ] && echo "TASKS_OK d=$d" || { echo "TASKS_FAIL d=$d"; rc=1; }
done
ls -la $O | cut -c1-160
echo "elapsed ${SECONDS}s"; exit $rc
