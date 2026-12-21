#!/bin/bash
# Option (a), approved by the coordinator on Dec 8: run ONE move-size job in place of one shard.  usage: q2parts_moves_slot.sh [OLD_PENDING_MOVES_JOB]
# Pause the feeder, wait until at most one shard of this test is running, cancel the old pending move-size job if one is named, submit q2parts_moves.sbatch once,
# resume the feeder as soon as the job has started (or after 10 minutes if it was moved out of cpu_short: then it is left pending and nothing else is tried).
B=/scratch/js16012/tmp/bypass; LOG=$B/q2parts_feeder.log; OLD=$1; PAT='_q2(m|b|s|mb) '
FP=$(ps -eo pid,cmd | awk '$2=="/bin/bash" && $3=="./q2parts_feeder.sh" {print $1}' | head -1); [ -n "$FP" ] || { echo "no feeder process; nothing done"; exit 1; }
kill -STOP $FP; echo "$(date +%T) feeder $FP paused for one move-size job" >> $LOG
until [ "$(squeue -r -u js16012 -h -o '%j %T' | grep -E "$PAT" | wc -l)" -le 1 ]; do sleep 30; done
[ -n "$OLD" ] && [ "$(squeue -h -j $OLD -o '%j %T' 2>/dev/null)" = "q2parts_moves PENDING" ] && { scancel $OLD; echo "$(date +%T) cancelled the stuck move-size job $OLD" >> $LOG; }
M=$(sbatch --parsable --nice=300 -J q2parts_moves $B/q2parts_moves.sbatch); echo "$(date +%T) move-size job $M submitted" >> $LOG; echo "moves $M" >> $B/q2parts_jobs.txt
st=""; for i in $(seq 1 60); do st=$(squeue -h -j $M -o %T 2>/dev/null); [ "$st" != PENDING ] && break; sleep 10; done
kill -CONT $FP; echo "$(date +%T) feeder $FP resumed (move-size job $M state: ${st:-finished})" >> $LOG
[ "$st" = PENDING ] && { echo "MOVES JOB $M STILL PENDING after 10 min: $(squeue -h -j $M -o '%P %r')"; exit 2; }
until [ -n "$(sacct -j $M -X -n -o State | grep -E 'COMPLETED|FAILED|CANCELLED|TIMEOUT')" ]; do sleep 10; done
echo "moves job $M: $(sacct -j $M -X -n -o State,Elapsed,Partition)"
