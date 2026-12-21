#!/bin/bash
# Dec 7 (v2, 20:30): FourRoom partial-swap evaluation shards.  Two routes at once, same job file (cpu_eval_wp.sbatch), exports, sharding (10) and nice 300:
#  (1) every unfinished shard has ONE job in the queue; the scheduler moves waiting ones to cs,all, where they start when the user's priority allows;
#  (2) whenever cpu_short (32 cores per user) has a free slot, the next unfinished shard that is still waiting outside cpu_short is cancelled and resubmitted
#      fresh, because a fresh job starts in cpu_short at once (scontrol update partition= is refused).
# Login node: only sbatch / squeue / scancel.  Holds route (2) while another eligible job of this user (not one of these runs) waits for cpu_short.
# State comes from chunk files and squeue: restart-safe.  Only jobs whose name matches PAT are ever cancelled.
B=/scratch/js16012/tmp/bypass; H=/scratch/js16012/hjepa_home; LOG=$B/q2parts_feeder.log; K=10; CAP=32; PAT='^c[ef]_fourroom_l2o_rand_uni(_ts4[34])?_q2(m|b|s|mb)$'
parts(){ case $1 in q2m) echo mean;; q2b) echo box;; q2s) echo std;; q2mb) echo mean+box;; esac; }
ndone(){ local d=$H/results/${1}_fd2/$2/p42/chunks n=0 i; for i in $(seq $3 $K 49); do [ -s $d/$(printf 'tasks_%03d-%03d.json' $i $((i+1))) ] && n=$((n+1)); done; echo $n; }
sub(){ local full=$1 tag=$2 extra=$3 name=$4 Q=$H/ckpts/fourroom/$1/seed42/len2_queue.pt
  sbatch --parsable --nice=300 $extra --job-name=$name --export=ALL,ENV=fourroom,FULL=$full,HELD=2,EVALCFG=fourroom_l2_seg,TAG=$tag,OVERRIDES=,QUEUE_OVERRIDE=$Q,QUEUE_OVERRIDE_PARTS=$(parts $tag),SHARDS=$K $B/cpu_eval_wp.sbatch; }
echo "$(date '+%F %T') feeder v2 start" >> $LOG
while :; do
  SQ=$(squeue -r -u js16012 -h -o "%i|%j|%T|%P|%C|%r|%K|%V" 2>/dev/null) || { sleep 60; continue; }; now=$(date +%s)
  used=$(echo "$SQ" | awk -F'|' -v p="$PAT" '($3=="RUNNING" && $4 ~ /cpu_short/) || ($2 ~ p && $3=="PENDING" && $4 ~ /cpu_short/) {s+=$5} END{print s+0}')
  others=$(echo "$SQ" | awk -F'|' -v p="$PAT" '$2 !~ p && $3=="PENDING" && $4 ~ /cpu_short/ && $6!="Dependency" && $6!="DependencyNeverSatisfied" {n++} END{print n+0}')
  left=0
  for tag in q2m q2b q2s q2mb; do for s in "" _ts43 _ts44; do full=fourroom_l2o_rand_uni$s; o=$H/results/${full}_fd2/$tag/p42
    [ -f $o/metrics.yaml ] && continue
    alld=1
    for sh in $(seq 0 $((K-1))); do
      [ "$(ndone $full $tag $sh)" -ge 5 ] && continue
      alld=0; left=$((left+1))
      row=$(echo "$SQ" | awk -F'|' -v n="ce_${full}_$tag" -v k=$sh '$2==n && $7==k {print; exit}')
      free=0; [ $others -eq 0 ] && [ $((used+16)) -le $CAP ] && free=1
      if [ -z "$row" ]; then                                                                                           # no job for this shard: give it one
        id=$(sub $full $tag "--array=$sh" ce_${full}_$tag) && { [ $free = 1 ] && used=$((used+16)); echo "$(date +%T) submitted $full $tag shard $sh: $id" >> $LOG; }
        continue
      fi
      IFS='|' read -r id nm stt prt cores rsn kk subt <<< "$row"
      if [ "$stt" = PENDING ] && [[ "$prt" != *cpu_short* ]] && [ $free = 1 ] && [ $(( now - $(date -d "$subt" +%s) )) -gt 600 ]; then   # waiting outside cpu_short while a slot is free: resubmit fresh
        scancel $id; nid=$(sub $full $tag "--array=$sh" ce_${full}_$tag) && { used=$((used+16)); echo "$(date +%T) moved $full $tag shard $sh to a fresh job: $id -> $nid" >> $LOG; }
      fi
    done
    if [ $alld = 1 ]; then                                                                                             # all 50 tasks done: the finish job writes metrics.yaml
      left=$((left+1))
      echo "$SQ" | awk -F'|' -v n="cf_${full}_$tag" '$2==n {f=1} END{exit !f}' && continue
      id=$(sub $full $tag "" cf_${full}_$tag) && echo "$(date +%T) submitted finish $full $tag: $id" >> $LOG
    fi
  done; done
  [ $left -eq 0 ] && { echo "$(date '+%F %T') all done, feeder exits" >> $LOG; exit 0; }
  sleep 60
done
