#!/bin/bash
# Dec 6: one-screen status of every Bursting run started today. Reads files only.
L=/scratch/js16012/H-JEPA_official/logs; H=/scratch/js16012/hjepa_home
echo "== results"; grep -h "^RESULT" $L/*.out 2>/dev/null | sort -u
echo "== trainings"; for f in $(ls -t $L/tr_*lewm*_*.out $L/tr_reacher_lewm*_*.out 2>/dev/null | head -6); do echo "$(basename $f): $(tr '\r' '\n' < $f | grep -E "Epoch|rc=|rror" | tail -1 | cut -c1-140)"; done
echo "== errors"; grep -l -E "Traceback|GPU_FAIL|CUDA out of memory|Killed|missing " $L/bant_*.out $L/tr_*lewm*.out $L/evh_*.out $L/evl*.out 2>/dev/null | head
echo "== queue"; /opt/slurm/bin/squeue -u $USER -o "%.9i %.26j %.3t %.10M %R" 2>/dev/null || ssh $(cat /proc/sys/kernel/hostname) '/opt/slurm/bin/squeue -u $USER -o "%.9i %.26j %.3t %.10M %R"'
