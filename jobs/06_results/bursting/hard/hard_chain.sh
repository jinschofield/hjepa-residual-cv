#!/bin/bash
# Dec 6. Run ON THE NODE (not in the container):  ssh NODE 'bash /scratch/js16012/burst_reacher/jobs/hard_chain.sh'
# Submits, all at once:  (1) Reacher-hard (joint tolerance 0.015 rad instead of 0.05) for the six trained models;
# (2) two single-level lower levels, ordinary and residual, 4 epochs each; (3) each lower level alone at both tolerances once trained.
export PATH=/opt/slurm/bin:$PATH; J=/scratch/js16012/burst_reacher/jobs; mkdir -p /scratch/js16012/H-JEPA_official/logs
s() { sbatch --parsable "$@"; }; HARD="REACHER_QPOS_TOL=0.015,RTAG=_hard"
for m in flat plain; do echo "hard $m: $(s --job-name=evh_reacher_$m --export=ALL,MODE=$m,$HARD $J/b_eval2.sbatch)"; done
for a in fixed2 rand_uni fact_fixed2_resid fact_uni_resid; do echo "hard $a: $(s --job-name=evh_reacher_$a --export=ALL,MODE=arm,FULL=reacher_l2o_$a,$HARD $J/b_eval2.sbatch)"; done
T1=$(s --job-name=tr_reacher_lewm --export=ALL,NAME=reacher_lewm $J/b_lewm.sbatch)
T2=$(s --job-name=tr_reacher_lewm_resid --export=ALL,NAME=reacher_lewm_resid,EXTRA="+level1.factored.mode=resid +level1.factored.lam=0" $J/b_lewm.sbatch)
echo "lower levels: ordinary $T1, residual $T2"
for t in $T1:reacher_lewm $T2:reacher_lewm_resid; do j=${t%%:*}; n=${t#*:}
  echo "$n alone: $(s --dependency=afterok:$j --job-name=evl_$n --export=ALL,MODE=lewm,FULL=$n $J/b_eval2.sbatch) $(s --dependency=afterok:$j --job-name=evlh_$n --export=ALL,MODE=lewm,FULL=$n,$HARD $J/b_eval2.sbatch)"; done
squeue -u $USER -o "%.9i %.26j %.3t %.10M %R"
