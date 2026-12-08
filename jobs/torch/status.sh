#!/bin/bash
H=/scratch/js16012/hjepa_home
squeue -u js16012 -h -o "%j %T" > /scratch/js16012/tmp/bypass/q.txt
echo "queue: $(grep -c RUNNING /scratch/js16012/tmp/bypass/q.txt) running, $(grep -c PENDING /scratch/js16012/tmp/bypass/q.txt) pending; lesion/graft pending $(grep -E 'nodelta|graft' /scratch/js16012/tmp/bypass/q.txt | grep -c PENDING) running $(grep -E 'nodelta|graft' /scratch/js16012/tmp/bypass/q.txt | grep -c RUNNING)"
for d in $H/results/*nodelta_fd2 $H/results/*graft_fd2 $H/results/*fact_uni_resid*_fd2 $H/results/*fact_uni_delta*_fd2 $H/results/*fact_uni_noskip*_fd2 $H/results/*fact_uni_lam0_ts4*_fd2 $H/results/fourroom_l2o_fact_uni_lam0_fd2; do [ -d $d ] || continue; v=""; for p in $d/*/p4*; do f=$p/metrics.yaml; [ -f $f ] && v="$v $(grep -iE 'success_rate' $f | head -1 | awk '{print $2}')"; done; [ -n "$v" ] && echo "$(basename $d):$v"; done
