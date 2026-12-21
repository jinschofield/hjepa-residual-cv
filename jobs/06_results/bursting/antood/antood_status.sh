#!/bin/bash
# Dec 8. Run: ssh NODE 'bash /scratch/js16012/burst_antood/jobs/antood_status.sh'
L=/scratch/js16012/H-JEPA_official/logs
echo "== results (planner seeds 42 43 44)"; grep -h "^RESULT ant" $L/ao_*.out 2>/dev/null | sort -u
echo "== last lines"; for f in $(ls -t $L/ao_*.out 2>/dev/null | head -6); do echo "-- $(basename $f)"; tail -n 3 $f | cut -c1-170; done
echo "== errors"; grep -l -E "Traceback|missing |out of memory|Killed|does not point" $L/ao_*.out 2>/dev/null || echo none
echo "== queue"; /opt/slurm/bin/squeue -u $USER -o "%.9i %.20j %.3t %.10M %R"
