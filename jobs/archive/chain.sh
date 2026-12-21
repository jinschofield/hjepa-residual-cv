#!/bin/bash
# usage: chain.sh HOSTJOB NAME "kind env arm" ...   Runs steps ONE AT A TIME inside my own running allocation HOSTJOB.
# Before each step: host has >= 90 min left, host MaxRSS leaves >= 2x the step's memory (step ~3 GB -> host MaxRSS <= 8 GB),
# and the host's CPU rate over the previous step did not fall below 9 cores.  Stops the chain otherwise.
J=$1; N=$2; shift 2; B=/scratch/js16012/tmp/bypass; LOG=$B/chain_$N.log
secs(){ python3 -c "
import sys; s=sys.argv[1]; d=0
if '-' in s: d,s=s.split('-'); d=int(d)
p=[float(x) for x in s.split(':')]
while len(p)<3: p=[0]+p
print(int(d*86400+p[0]*3600+p[1]*60+p[2]))" "$1"; }
cpu(){ secs "$(sstat -j $J.batch -n -P -o AveCPU 2>/dev/null | head -1)"; }
c0=$(cpu); t0=$(date +%s)
for step in "$@"; do
  set -- $step; tag=$(echo $step | tr ' ' '_')
  left=$(secs "$(squeue -h -j $J -o %L)"); rss=$(sstat -j $J.batch -n -P -o MaxRSS 2>/dev/null | head -1 | tr -d K)
  [ -z "$left" ] || [ "$left" -lt 5400 ] && { echo "$(date +%T) STOP: host $J has ${left}s left (< 90 min)" >> $LOG; exit 0; }
  [ "${rss:-0}" -gt 8000000 ] && { echo "$(date +%T) STOP: host MaxRSS ${rss}K leaves too little memory" >> $LOG; exit 0; }
  echo "$(date +%T) start $step (host left ${left}s, MaxRSS ${rss}K)" >> $LOG
  srun --jobid=$J --overlap -n1 -c4 --mem=6G nice -n 10 $B/step_run.sh $step > $B/step_$tag.log 2>&1; rc=$?
  c1=$(cpu); t1=$(date +%s); rate=$(python3 -c "print(round(($c1-$c0)/max($t1-$t0,1),1))"); echo "$(date +%T) end $step rc=$rc wall $((t1-t0))s host cpu rate $rate cores" >> $LOG
  [ $((t1-t0)) -gt 120 ] && python3 -c "import sys; sys.exit(0 if $rate >= 9 else 1)" || { [ $((t1-t0)) -gt 120 ] && { echo "$(date +%T) STOP: host slowed to $rate cores" >> $LOG; exit 0; }; }
  c0=$c1; t0=$t1
done
echo "$(date +%T) chain finished" >> $LOG
