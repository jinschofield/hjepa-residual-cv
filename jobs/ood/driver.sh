#!/bin/bash
# Dec 8: run my five small jobs through cpu_short when it has room. Never more than two of mine active (8 cores, less than one 16-core slot).
# Touches only jobs whose ids it recorded itself (oodp_*). Pattern from the coordinator: cancel my own pending job and resubmit it fresh into cpu_short.
B=/scratch/js16012/tmp/ood_pieces; O=/scratch/js16012/hjepa_home/eval_trajs/ood_pieces; LOG=$B/driver.log; cd $B
log(){ echo "$(date +%H:%M:%S) $*" >> $LOG; }
sq(){ timeout 60 squeue -u js16012 -h -r "$@" 2>/dev/null; }
used(){ local o; o=$(timeout 60 squeue -u js16012 -h -r -t R -o "%C %P" 2>/dev/null) || { echo 99; return; }; echo "$o" | awk '$2=="cpu_short"{s+=$1} END{print s+0}'; }   # 99 = squeue failed: assume no room
state(){ local s; s=$(sq -j $1 -o "%T %P" | head -1); [ -n "$s" ] && { echo "$s"; return; }; sleep 5; s=$(sq -j $1 -o "%T %P" | head -1); [ -n "$s" ] && { echo "$s"; return; }; timeout 60 sacct -j $1 -X -n -o State%12 2>/dev/null | head -1 | awk '{print $1" -"}'; }
declare -A JID ARGS DONE TRIES
ARGS[f42]="--export=ALL,GSEED=42 --job-name=oodp_fourroom gen_fourroom.sbatch"; ARGS[a9]="--export=ALL,DSPEC=9:500 --job-name=oodp_ant9 gen_ant.sbatch"
ARGS[f43]="--export=ALL,GSEED=43 --job-name=oodp_fourroom gen_fourroom.sbatch"; ARGS[a6]="--export=ALL,DSPEC=6:320 --job-name=oodp_ant6 gen_ant.sbatch"; ARGS[mg]="--job-name=oodp_merge merge.sbatch"
JID[f42]=${F42:-}; JID[a9]=${A9:-}; TRIES[f42]=1; TRIES[a9]=1; ORDER="f42 a9 f43 a6"
sub(){ JID[$1]=$(sbatch --parsable --partition=cpu_short ${ARGS[$1]}); TRIES[$1]=$(( ${TRIES[$1]:-0}+1 )); log "submitted $1 into cpu_short: ${JID[$1]} (try ${TRIES[$1]})"; }
log "driver start"
while :; do
  active=0; alldone=1
  for k in $ORDER; do
    [ -n "${DONE[$k]}" ] && continue; alldone=0; j=${JID[$k]}; [ -z "$j" ] && continue
    st=$(state $j); s=${st%% *}; p=${st##* }
    case "$s" in
      COMPLETED) DONE[$k]=1; log "$k done ($j)";;
      RUNNING|COMPLETING|CONFIGURING) active=$((active+1));;
      PENDING) if [[ "$p" != *cpu_short* ]] && [ $(( $(used)+4 )) -le 32 ] && [ ${TRIES[$k]:-0} -lt 3 ]; then scancel $j; log "cancelled my pending $j ($k, partition $p)"; sleep 3; sub $k; fi; active=$((active+1));;
      FAILED|TIMEOUT|CANCELLED*|OUT_OF_ME*|NODE_FAIL) log "$k ended $s ($j): stopping"; exit 1;;
      *) active=$((active+1));;
    esac
  done
  [ $alldone = 1 ] && break
  for k in $ORDER; do                                   # start the next job not yet submitted, if fewer than two of mine are active and cpu_short has room
    [ -n "${DONE[$k]}" ] || [ -n "${JID[$k]}" ] && continue
    [ $active -lt 2 ] && [ $(( $(used)+4 )) -le 32 ] && { sub $k; active=$((active+1)); }
  done
  sleep 40
done
sub mg; j=${JID[mg]}
until s=$(state $j); [[ "$s" == COMPLETED* || "$s" == FAILED* || "$s" == TIMEOUT* || "$s" == CANCELLED* ]]; do sleep 30; done
log "merge ended: $s ($j)"; echo "ALL_DONE merge $s"; tail -n 5 $LOG
