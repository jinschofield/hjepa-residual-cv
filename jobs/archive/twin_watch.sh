#!/bin/bash
# Cancels the still-pending twin of MY OWN duplicate jobs once its copy is running or done.  Only job ids listed in twins.txt are ever cancelled.
T=/scratch/js16012/tmp/bypass/twins.txt; LOG=/scratch/js16012/tmp/bypass/twin_watch.log
while :; do
  live=0
  while read e a o c; do
    [ -z "$c" ] && continue
    so=$(squeue -h -j $o -o %T 2>/dev/null); sc=$(squeue -h -j $c -o %T 2>/dev/null)
    [ -n "$so$sc" ] && live=1
    if [ "$so" = PENDING ] && { [ "$sc" = RUNNING ] || { [ -z "$sc" ] && sacct -j $c -X -n -o State 2>/dev/null | grep -q COMPLETED; }; }; then scancel $o; echo "$(date +%H:%M:%S) $e $a: copy $c is $sc/done, cancelled original $o" >> $LOG; fi
    if [ "$sc" = PENDING ] && { [ "$so" = RUNNING ] || { [ -z "$so" ] && sacct -j $o -X -n -o State 2>/dev/null | grep -q COMPLETED; }; }; then scancel $c; echo "$(date +%H:%M:%S) $e $a: original $o is $so/done, cancelled copy $c" >> $LOG; fi
  done < $T
  [ $live = 0 ] && { echo "$(date +%H:%M:%S) all twins gone" >> $LOG; exit 0; }
  sleep 40
done
