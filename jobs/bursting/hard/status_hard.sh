#!/bin/bash
# Dec 6: one-screen status of the Reacher-hard and lower-level runs. Reads files only.
L=/scratch/js16012/H-JEPA_official/logs; H=/scratch/js16012/hjepa_home
echo "== lower levels (4 epochs)"; for n in reacher_lewm reacher_lewm_resid; do f=$(ls -t $L/tr_${n}_*.out 2>/dev/null | head -1); echo "$n: $( [ -f $H/ckpts/reacher/$n/seed42/DONE ] && echo DONE || ( [ -n "$f" ] && tail -c 3000 $f | tr '\r' '\n' | grep -E "Epoch|rc=|rror" | tail -1 | cut -c1-150 ) )"; done
echo "== results (planner seeds 42 43 44); _hard = tolerance 0.015 rad"; grep -h "^RESULT" $L/evh_reacher_*.out $L/evl_*.out $L/evlh_*.out $L/ev_reacher_*.out 2>/dev/null | sort -u
echo "== errors"; grep -l -E "Traceback|GPU_FAIL|CUDA out of memory|rc=1" $L/evh_*.out $L/evl*_*.out $L/tr_reacher_lewm*.out 2>/dev/null | head
echo "== queue"; /opt/slurm/bin/squeue -u $USER -o "%.9i %.26j %.3t %.10M %R" 2>/dev/null || ssh $(cat /proc/sys/kernel/hostname) '/opt/slurm/bin/squeue -u $USER -o "%.9i %.26j %.3t %.10M %R"'
