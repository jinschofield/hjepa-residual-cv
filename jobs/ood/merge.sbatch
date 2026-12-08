#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=oodp_merge
#SBATCH --output=/scratch/js16012/tmp/ood_pieces/logs/%x_%j.out
# Dec 8: merge the FourRoom 1-door halves, link the existing levels into the folder, and print the check of all six files. No model loaded.
source /scratch/js16012/tmp/ood_pieces/common.sh
[ -f $O/fourroom_doors1_goal35_n50_d1.pt ] || $P $B/merge.py 2>&1 | grep -v -i "warn\|deprecat" | cut -c1-1500
ln -sfn ../fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt $O/fourroom_doors2_goal75_n50_d1.pt
ln -sfn ../fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt $O/fourroom_doors3_goal115_n50_d1.pt
ln -sfn ../ant/expert_grid_d3_n50.pt $O/ant_cells3_n50.pt
ls -la $O | cut -c1-170
$P $B/verify.py 2>&1 | grep -v -i "warn\|deprecat" | cut -c1-1100
