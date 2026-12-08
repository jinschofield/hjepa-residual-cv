#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --job-name=oodp_fourroom
#SBATCH --output=/scratch/js16012/tmp/ood_pieces/logs/%x_%j.out
# Dec 8: FourRoom tasks with exactly ONE door between start and goal, 35 steps (the 2-door set is 75 steps, the 3-door set 115: 40 per added door).
# Same generator, data config and options as the 3-door set of Dec 5 (far_tasks_gen.sbatch). The smoke test took 30-36 s per task, so 50 tasks do not fit
# a 30-minute job: two halves of 25 tasks (GSEED=42 and 43) are generated and merged by merge.sbatch. Only the 1-distractor file is kept, as for the other levels.
source /scratch/js16012/tmp/ood_pieces/common.sh; s=${GSEED:?}; S=$O/_gen_fourroom_s$s; mkdir -p $S; F=$S/fourroom_tp35_cross1_goal35_n25_d1.pt
[ -f $F ] || $P scripts/generate_fourroom_eval_tasks.py --data-config-path ../scripts/data/config/fourroom_tp35_d0to5.yaml --output-dir $S --output-stem fourroom_tp35 --cross-n-rooms 1 --max-steps 35 --num-episodes 25 --seed $s 2>&1 | grep -v -i "warn\|deprecat" | tr '\r' '\n' | tail -9 | cut -c1-300
rm -f $S/fourroom_tp35_cross1_goal35_n25_d[02345].pt; ls -la $S | cut -c1-150
[ -f $F ] && echo "GEN_FOURROOM_OK seed $s elapsed ${SECONDS}s" || { echo GEN_FOURROOM_FAIL; exit 1; }
