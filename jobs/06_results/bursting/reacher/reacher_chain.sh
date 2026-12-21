#!/bin/bash
# Run ON THE NODE (not in the container):  ssh NODE 'bash /scratch/js16012/burst_reacher/jobs/reacher_chain.sh'
# Submits the whole Reacher pipeline with dependencies. One A100 per job. Safe to run again: finished stages exit at once.
export PATH=/opt/slurm/bin:$PATH; J=/scratch/js16012/burst_reacher/jobs; mkdir -p /scratch/js16012/H-JEPA_official/logs /scratch/js16012/hjepa_home/eval_trajs/reacher
cp -n /scratch/js16012/burst_reacher/eval_trajs/reacher/*.pt /scratch/js16012/hjepa_home/eval_trajs/reacher/
s() { sbatch --parsable "$@"; }
B=$(s $J/reacher_base.sbatch) || exit 1
G1=$(s --dependency=afterok:$B --job-name=ev_reacher_flat --export=ALL,MODE=flat $J/b_eval.sbatch)
G2=$(s --dependency=afterok:$B --job-name=ev_reacher_plain --export=ALL,MODE=plain $J/b_eval.sbatch)
C=$(s --dependency=afterok:$B --job-name=cache_reacher $J/b_cache.sbatch)
S1=$(s --dependency=afterok:$C --job-name=sw_reacher_a --export=ALL,ARMS="reacher_l2o_fixed2 reacher_l2o_fact_uni_resid" $J/b_sweep.sbatch)
S2=$(s --dependency=afterok:$C --job-name=sw_reacher_b --export=ALL,ARMS="reacher_l2o_rand_uni reacher_l2o_fact_fixed2_resid" $J/b_sweep.sbatch)
for a in fixed2 fact_uni_resid; do s --dependency=afterok:$S1 --job-name=ev_reacher_$a --export=ALL,MODE=arm,FULL=reacher_l2o_$a $J/b_eval.sbatch; done
for a in rand_uni fact_fixed2_resid; do s --dependency=afterok:$S2 --job-name=ev_reacher_$a --export=ALL,MODE=arm,FULL=reacher_l2o_$a $J/b_eval.sbatch; done
echo "base $B | gate $G1 $G2 | cache $C | sweeps $S1 $S2"; squeue -u $USER -o "%.9i %.22j %.3t %.10M %R"
