#!/bin/bash
# Dec 8: FourRoom 1-door OOD level (user approved): plain, all three, flat; training seed 42; planner seeds 42 43 44; 5 shards + 1 finish job per run.
# Keeps at most 2 of its 16-core jobs in cpu_short (32-core cap); yields while another of the user's jobs waits for cpu_short; restart-safe (chunk files + squeue).
D=/scratch/js16012/tmp/ood_pieces/eval; H=/scratch/js16012/hjepa_home; LOG=$D/ood1_feeder.log; K=5; CAP=32; PAT='^o1[ef]_'
OV="load_eval_trajs_path=assets/eval_trajs/ood_pieces/fourroom_doors1_goal35_n50_d1.pt eval.goal_offset_steps=28 eval.eval_budget=98"
runs="plain:$H/ckpts/fourroom/fourroom_l2o_fixed2_fd2/seed42/fourroom_l2o_fixed2_fd2_object.ckpt:fourroom_l2_seg:$H/results/fourroom_l2o_fixed2_fd2/cpu_ood1
all3:$H/ckpts/fourroom/fourroom_l2o_fact_uni_resid_fd2/seed42/fourroom_l2o_fact_uni_resid_fd2_object.ckpt:fourroom_l2_seg:$H/results/fourroom_l2o_fact_uni_resid_fd2/cpu_ood1
flat:$H/ckpts/fourroom/fourroom_hjepa_l2/seed42/fourroom_hjepa_l2_object.ckpt:fourroom_flat:$H/results/fourroom_hjepa_l2/cpu_flat_ood1"
ndone(){ local d=$1/chunks n=0 i; for i in $(seq $2 $K 49); do [ -s $d/$(printf 'tasks_%03d-%03d.json' $i $((i+1))) ] && n=$((n+1)); done; echo $n; }
sub(){ local m=$1 pol=$2 cfg=$3 out=$4 s=$5 extra=$6 name=$7 dev="solver.solvers.level1.device=cpu"; [ $m != flat ] && dev="$dev solver.solvers.level2.device=cpu"
  sbatch --parsable --nice=100 $extra --job-name=$name --export="ALL,POLICY=$pol,EVALCFG=$cfg,OUT=$out,SEED=$s,SHARDS=$K,OVERRIDES=$OV,DEVOV=$dev" $D/ood_eval.sbatch; }
echo "$(date '+%F %T') feeder start" >> $LOG
while :; do
  SQ=$(squeue -u js16012 -h -o "%i|%j|%T|%P|%C|%r|%K|%V" 2>/dev/null) || { sleep 60; continue; }; now=$(date +%s)
  echo "$SQ" | awk -F'|' -v p="$PAT" '$2 ~ p && $3=="PENDING" && $4 !~ /cpu_short/ {print $1" "$2" "$8}' | while read id nm sub_; do
    age=$(( now - $(date -d "$sub_" +%s) )); [ $age -gt 600 ] && { scancel $id; echo "$(date +%T) cancelled my stale pending $id $nm" >> $LOG; }; done
  used=$(echo "$SQ" | awk -F'|' -v p="$PAT" '($3=="RUNNING" && $4 ~ /cpu_short/) || ($2 ~ p && $3=="PENDING") {s+=$5} END{print s+0}')
  others=$(echo "$SQ" | awk -F'|' -v p="$PAT" '$2 !~ p && $3=="PENDING" && $4 ~ /cpu_short/ && $6!="Dependency" {n++} END{print n+0}')
  left=0
  for s in 42 43 44; do while IFS=: read m pol cfg out; do o=$out/p$s; [ -f $o/metrics.yaml ] && continue; alld=1
    for sh in $(seq 0 $((K-1))); do [ "$(ndone $o $sh)" -ge 10 ] && continue; alld=0; left=$((left+1))
      echo "$SQ" | awk -F'|' -v n="o1e_${m}_$s" -v k=$sh '$2==n && $7==k {f=1} END{exit !f}' && continue
      if [ $others -eq 0 ] && [ $((used+16)) -le $CAP ]; then id=$(sub $m $pol $cfg $out $s "--array=$sh" o1e_${m}_$s) && { used=$((used+16)); echo "$(date +%T) submitted $m p$s shard $sh: $id" >> $LOG; }; fi
    done
    if [ $alld = 1 ]; then left=$((left+1)); echo "$SQ" | awk -F'|' -v n="o1f_${m}_$s" '$2==n {f=1} END{exit !f}' && continue
      if [ $others -eq 0 ] && [ $((used+16)) -le $CAP ]; then id=$(sub $m $pol $cfg $out $s "" o1f_${m}_$s) && { used=$((used+16)); echo "$(date +%T) submitted finish $m p$s: $id" >> $LOG; }; fi; fi
  done <<< "$runs"; done
  [ $left -eq 0 ] && { echo "$(date '+%F %T') all done, feeder exits" >> $LOG; exit 0; }
  sleep 60
done
