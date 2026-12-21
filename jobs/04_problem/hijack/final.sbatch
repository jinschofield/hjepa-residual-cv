#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/js16012/tmp/bypass/hijack/%x_%j.out
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
P=/scratch/js16012/envs/hjepa/bin/python; R=/scratch/js16012/tmp/bypass/hijack; O=/scratch/js16012/hjepa_talks/cv_thu/hijack
$P $R/hijack_analyze.py $O _full > $R/final_hijack.log 2>&1 &
$P $R/forget_analyze.py $O _full > $R/final_forget.log 2>&1 &
wait
$P -I $R/pooled_charts.py $O _full; echo done
