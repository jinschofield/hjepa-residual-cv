#!/bin/bash
# Dec 8: CEM at level 2 vs gradient descent, plain vs residual (prediction: cem_resid_prediction_dec8.md). Modelled on ood1_feeder.sh.
# MODE=smoke: one 1-task shard (FourRoom plain, seed 42), then exit. MODE=full (default): all runs in ENVS, 5 shards + 1 finish job each.
# Keeps at most 2 of its 16-core jobs in cpu_short (32-core cap shared with other feeders); yields while another job of the user waits for
# cpu_short; cancels its own pending jobs that lost cpu_short after 10 min and resubmits them; restart-safe (chunk files + squeue).
B=/scratch/js16012/tmp/bypass; H=/scratch/js16012/hjepa_home; LOG=$B/cem2_feeder.log; K=5; CAP=32; PAT='^c2[efs]_'; MODE=${MODE:-full}; ENVS=${ENVS:-fourroom pusht cube}
runs(){ for e in $ENVS; do for a in l2o_fixed2 l2o_fact_fixed2_resid; do for s in "" _ts43 _ts44; do echo "$e ${e}_$a$s cem2 ${e}_l2_seg_cem2"; done; done
        [ $e = fourroom ] && for s in _ts43 _ts44; do echo "$e fourroom_l2o_fact_fixed2_resid$s wp fourroom_l2_seg"; done; done; }
ndone(){ local d=$H/results/${1}_fd2/$2/p42/chunks n=0 i; for i in $(seq $3 $4 49); do [ -s $d/$(printf 'tasks_%03d-%03d.json' $i $((i+1))) ] && n=$((n+1)); done; echo $n; }
sub(){ sbatch --parsable --nice=100 $5 --job-name=$4 --export=ALL,ENV=$1,FULL=$2,HELD=2,EVALCFG=$6,TAG=$3,OVERRIDES=,SHARDS=$7 $B/cpu_eval_cem.sbatch; }
echo "$(date '+%F %T') feeder start MODE=$MODE ENVS=$ENVS" >> $LOG
while :; do
  SQ=$(squeue -u js16012 -h -o "%i|%j|%T|%P|%C|%r|%K|%V" 2>/dev/null) || { sleep 60; continue; }; now=$(date +%s)
  echo "$SQ" | awk -F'|' -v p="$PAT" '$2 ~ p && $3=="PENDING" && $4 !~ /cpu_short/ {print $1" "$2" "$8}' | while read id nm sub_; do
    age=$(( now - $(date -d "$sub_" +%s) )); [ $age -gt 600 ] && { scancel $id; echo "$(date +%T) cancelled my stale pending $id $nm" >> $LOG; }; done
  used=$(echo "$SQ" | awk -F'|' -v p="$PAT" '($3=="RUNNING" && $4 ~ /cpu_short/) || ($2 ~ p && $3=="PENDING") {s+=$5} END{print s+0}')
  others=$(echo "$SQ" | awk -F'|' -v p="$PAT" '$2 !~ p && $3=="PENDING" && $4 ~ /cpu_short/ && $6!="Dependency" {n++} END{print n+0}')
  if [ $MODE = smoke ]; then
    if [ "$(ndone fourroom_l2o_fixed2 cem2 0 50)" -ge 1 ]; then echo "$(date '+%F %T') smoke task done, feeder exits" >> $LOG; exit 0; fi
    echo "$SQ" | awk -F'|' '$2=="c2s_smoke" {f=1} END{exit !f}' || { [ $others -eq 0 ] && [ $((used+16)) -le $CAP ] && id=$(sub fourroom fourroom_l2o_fixed2 cem2 c2s_smoke "--array=0" fourroom_l2_seg_cem2 50) && echo "$(date +%T) submitted smoke: $id" >> $LOG; }
    sleep 60; continue; fi
  left=0
  while read e full tag cfg; do o=$H/results/${full}_fd2/$tag/p42; [ -f $o/metrics.yaml ] && continue; alld=1
    for sh in $(seq 0 $((K-1))); do [ "$(ndone $full $tag $sh $K)" -ge 10 ] && continue; alld=0; left=$((left+1))
      echo "$SQ" | awk -F'|' -v n="c2e_${full}_$tag" -v k=$sh '$2==n && $7==k {f=1} END{exit !f}' && continue
      if [ $others -eq 0 ] && [ $((used+16)) -le $CAP ]; then id=$(sub $e $full $tag c2e_${full}_$tag "--array=$sh" $cfg $K) && { used=$((used+16)); echo "$(date +%T) submitted $full $tag shard $sh: $id" >> $LOG; }; fi
    done
    if [ $alld = 1 ]; then left=$((left+1)); echo "$SQ" | awk -F'|' -v n="c2f_${full}_$tag" '$2==n {f=1} END{exit !f}' && continue
      if [ $others -eq 0 ] && [ $((used+16)) -le $CAP ]; then id=$(sub $e $full $tag c2f_${full}_$tag "" $cfg $K) && { used=$((used+16)); echo "$(date +%T) submitted finish $full $tag: $id" >> $LOG; }; fi; fi
  done <<< "$(runs)"
  [ $left -eq 0 ] && { echo "$(date '+%F %T') all done, feeder exits" >> $LOG; exit 0; }
  sleep 60
done
