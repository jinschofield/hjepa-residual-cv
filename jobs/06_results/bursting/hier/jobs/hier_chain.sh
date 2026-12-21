#!/bin/bash
# Dec 9. Run ON THE NODE:  ssh NODE 'WAVE=1 bash /scratch/js16012/burst_hier/jobs/hier_chain.sh'      (DRY=1 prints without submitting)
#   WAVE=1  ALL on the CV account (ACCT_LOWER): lower levels at seeds 43 44, each followed by its flat-planner evaluation (planner seeds
#           42 43 44 packed): residual in FourRoom, AntMaze, Cube (+ Push-T if "full") and ordinary (mode full) in FourRoom and Cube.
#           10 jobs (12 if Push-T is "full"). Plus far-goal baselines on the plain lower level at training seeds 43 44 (existing l2o arms
#           copied from Torch; hier_eval BASE=1, 3 planner seeds per GPU): AntMaze ant_l2_seg_d5 and FourRoom far_c3.              16 jobs
#   WAVE=2  per environment whose three lower seeds are DONE: one cache job (seeds 42 43 44 packed), then one training job per arm
#           (training seeds 42 43 44 packed, afterok on the cache job). DL account.                                          4 x (1 + 4) = 20 jobs
#   WAVE=3  per (arm, training seed, evaluation): three planner seeds packed on one GPU; afterok on the arm's training job if it is
#           still queued, otherwise only once the twin exists. DL account. FourRoom 24, AntMaze 24, Cube 12, Push-T 12 (4 if "fallback").
# Push-T "fallback" (46 GB training file not here, see hier_check): no lower seeds 43 44; wave 2 trains the four arms at seed 42 in ONE job
# on the shipped seed-42 cache; wave 3 evaluates training seed 42 only.
# Safe to re-run at any time: skips finished work and work in the queue; first cancels its OWN pending jobs (names hl_/hc_/ht_/he_) that
# can never start (DependencyNeverSatisfied, e.g. after a NODE_FAIL of the job they waited for) and lists recent NODE_FAIL/FAILED/TIMEOUT
# states of its jobs, which are then resubmitted because their work is not finished.
# ENVS (default by wave), ARMS_RUN, ACCT, FORCE=1 (wave 2 with fewer than three lower seeds), EVIS (subset of evaluation indices).
source /scratch/js16012/burst_hier/jobs/hier_common.sh; W=${WAVE:?WAVE=1, 2 or 3}; nsub=0
A=${ACCT:-ds_ga_1008_002-2026fa}; AL=${ACCT_LOWER:-csci_ga_2271-2026fa}; DE="fourroom ant pusht cube"; case $W in 1|2|3) ;; *) echo "WAVE?"; exit 1;; esac
s() { if [ -n "${DRY:-}" ]; then echo "(dry run)"; else sbatch --parsable -A $A "$@"; fi; }
sl() { if [ -n "${DRY:-}" ]; then echo "(dry run)"; else sbatch --parsable -A $AL "$@"; fi; }
echo "wave $W, account $A$([ $W = 1 ] && echo " (lower levels: $AL)")${DRY:+   DRY RUN}   Push-T path: $(pathmode pusht)"
for a in $A $([ $W = 1 ] && echo $AL); do echo "probe $a: $(sbatch --test-only -A $a --partition=c12m85-a100-1 --gres=gpu:1 --wrap=true 2>&1 | head -1 | cut -c1-110)"; done
SQ=$(squeue -h -u $USER -o "%i|%j|%T|%r" 2>/dev/null)
echo "$SQ" | awk -F'|' '$2 ~ /^(hl|hc|ht|he|hb)_/ && $3=="PENDING" && $4 ~ /DependencyNeverSatisfied/ {print $1" "$2}' | while read id nm; do
  if [ -n "${DRY:-}" ]; then echo "would cancel $id $nm (DependencyNeverSatisfied)"; else scancel $id && echo "cancelled $id $nm (DependencyNeverSatisfied)"; fi; done
[ -n "${DRY:-}" ] || SQ=$(squeue -h -u $USER -o "%i|%j|%T|%r" 2>/dev/null)
sacct -u $USER -S $(date -d '-4 days' +%F) -X -n -P -o JobID,JobName,State 2>/dev/null | awk -F'|' '$2 ~ /^(hl|hc|ht|he|hb)_/ && $3 ~ /NODE_FAIL|FAILED|TIMEOUT|OUT_OF_ME/ {print "earlier: "$1" "$2" "$3}' | tail -12
Q=$(echo "$SQ" | cut -d'|' -f2); qid() { echo "$SQ" | awk -F'|' -v n="$1" '$2==n {print $1; exit}'; }
for e in ${ENVS:-$DE}; do envrow2 $e || continue; echo; echo "## $e"
  if [ $W = 1 ]; then
    if [ $e = ant ] || [ $e = fourroom ]; then hrow $e 42; IFS='|' read -r EVC TAG TF OV <<< "$(evalrow 2)"      # far-goal baselines, seeds 43 44
      [ -f $R/h_jepa/$TF ] || echo "$e baselines: BLOCKED, task file $TF missing (run hier_install.sh)"
      [ -f $R/h_jepa/$TF ] && for arm in $ARMS; do for ts in 43 44; do T=$(basename_ $e $arm $ts)_fd2; n=hb_${e}_${arm#l2o_}_s${ts}_$TAG
        have=$(for p in 42 43 44; do [ -f $H/results/$T/$TAG/p$p/metrics.yaml ] && echo x; done | wc -l); [ $have -eq 3 ] && { echo "$T $TAG: done"; continue; }
        echo "$Q" | grep -qx $n && { echo "$n: in the queue"; continue; }
        [ -f $H/ckpts/$ENVDIR/$T/seed42/${T}_object.ckpt ] || { echo "$T: BLOCKED, baseline twin missing (run hier_install.sh)"; continue; }
        echo "$T $TAG (baseline): $(sl --job-name=$n --export=ALL,E=$e,TS=$ts,ARM=$arm,EVI=2,BASE=1 $JH/hier_eval.sbatch)"; nsub=$((nsub+1)); done; done; fi
    for VAR in resid $([ $e = fourroom ] || [ $e = cube ] && echo ord); do                          # lower seeds 43 44 + flat-planner evaluation
      [ $VAR = resid ] && [ "$(pathmode $e)" = fallback ] && { echo "$e: fallback path, no residual lower seeds 43 44 (training file not here)"; continue; }
      TS=42; lowervars; lower_recipe >/dev/null || { echo "$e $VAR: BLOCKED, seed-42 $LN (config.yaml) missing or of the wrong kind in $H/ckpts/$ENVDIR/$LN/seed42"; continue; }
      for TS in 43 44; do lowervars; n=hl_${e}_${VAR}_s$TS
        ev=$(for p in 42 43 44; do [ -f $LRES/p$p/metrics.yaml ] && echo x; done | wc -l)
        [ -f $LD/DONE ] && [ $ev -eq 3 ] && { echo "$LN seed $TS: DONE, flat planner $(for p in 42 43 44; do grep -h ^success_rate $LRES/p$p/metrics.yaml | awk '{printf "%s ",$2}'; done)"; continue; }
        echo "$Q" | grep -qx $n && { echo "$n: in the queue"; continue; }
        if [ ! -f $LD/DONE ]; then [ -f $H/$TRAINH5.h5 ] && [ "$(stat -L -c %s $H/$TRAINH5.h5)" -eq $TRAINBYTES ] && [ -f $H/$VALH5.h5 ] && [ "$(stat -L -c %s $H/$VALH5.h5)" -eq $VALBYTES ] || { echo "$n: BLOCKED, data not complete ($TRAINH5.h5, $VALH5.h5)"; continue; }; fi
        [ -f $R/h_jepa/assets/eval_trajs/$TASKDIR/$TASKFILE ] || { echo "$n: BLOCKED, flat task file $TASKDIR/$TASKFILE missing"; continue; }
        echo "$LN seed $TS ($([ -f $LD/DONE ] && echo "trained; flat evaluation $ev/3 done" || echo "$LEP epochs, batch $LBS, then flat evaluation")): $(sl --job-name=$n --export=ALL,E=$e,TS=$TS,VAR=$VAR $JH/hier_lower.sbatch)"; nsub=$((nsub+1)); done
    done
  elif [ $W = 2 ]; then
    want=$(tseeds $e); ready=""; for ts in $want; do hrow $e $ts; [ -f $LEWMD/DONE ] && [ -f $LEWMOBJ ] && ready="$ready $ts"; done; ready=$(echo $ready)
    [ "$ready" = "$want" ] || [ -n "${FORCE:-}" -a -n "$ready" ] || { echo "$e: waiting for lower seeds (want: $want; DONE: ${ready:-none})"; continue; }
    cmiss=""; for ts in $ready; do hrow $e $ts; [ -f ${CP}_train.pt ] && [ -f ${CP}_val.pt ] || cmiss="$cmiss $ts"; done
    cj=$(qid hc_$e); dep=""
    if [ -n "$cj" ]; then echo "hc_$e: in the queue ($cj)"; dep="--dependency=afterok:$cj"
    elif [ -n "$cmiss" ]; then cj=$(s --job-name=hc_$e --export=ALL,E=$e,SEEDS="$ready" $JH/hier_cache.sbatch); echo "hc_$e caches for seeds$cmiss: $cj"; nsub=$((nsub+1)); [ -n "${DRY:-}" ] || dep="--dependency=afterok:$cj"
    else echo "$e: caches present for seeds $ready"; fi
    if [ "$(echo $ready | wc -w)" = 1 ]; then n=ht_${e}_all; need=""                 # one seed (Push-T fallback): the four arms in one job
      for arm in ${ARMS_RUN:-$ARMS}; do F=$(armname $e $arm $ready); [ -f $H/ckpts/$ENVDIR/$F/seed42/DONE ] && [ -f $H/ckpts/$ENVDIR/${F}_fd2/seed42/DONE ] || need="$need $arm"; done
      if [ -z "$need" ]; then echo "$e: all arms trained at seed $ready"; elif echo "$Q" | grep -qx $n; then echo "$n: in the queue"
      else echo "arms$need at seed $ready: $(s $dep --job-name=$n --export=ALL,E=$e,ARMS_RUN="$(echo $need)",SEEDS=$ready $JH/hier_train.sbatch)"; nsub=$((nsub+1)); fi; continue; fi
    for arm in ${ARMS_RUN:-$ARMS}; do n=ht_${e}_${arm#l2o_}; need=""
      for ts in $ready; do F=$(armname $e $arm $ts); [ -f $H/ckpts/$ENVDIR/$F/seed42/DONE ] && [ -f $H/ckpts/$ENVDIR/${F}_fd2/seed42/DONE ] || need="$need $ts"; done
      [ -z "$need" ] && { echo "$arm: trained at seeds $ready"; continue; }; echo "$Q" | grep -qx $n && { echo "$n: in the queue"; continue; }
      echo "$arm seeds$need: $(s $dep --job-name=$n --export=ALL,E=$e,ARMS_RUN=$arm,SEEDS="$(echo $need)" $JH/hier_train.sbatch)"; nsub=$((nsub+1)); done
  else
    hrow $e 42; for k in $(seq 1 $(nevals)); do [ -n "${EVIS:-}" ] && ! echo " $EVIS " | grep -q " $k " && continue
      IFS='|' read -r EVC TAG TF OV <<< "$(evalrow $k)"; [ -f $R/h_jepa/$TF ] || { echo "$e $TAG: BLOCKED, task file $TF missing"; continue; }
      for arm in $ARMS; do tj=$(qid ht_${e}_${arm#l2o_}); [ -z "$tj" ] && tj=$(qid ht_${e}_all); for ts in $(tseeds $e); do T=$(armname $e $arm $ts)_fd2; n=he_${e}_${arm#l2o_}_s${ts}_$TAG
        have=$(for p in 42 43 44; do [ -f $H/results/$T/$TAG/p$p/metrics.yaml ] && echo x; done | wc -l); [ $have -eq 3 ] && { echo "$T $TAG: done"; continue; }
        echo "$Q" | grep -qx $n && { echo "$n: in the queue"; continue; }
        if [ -f $H/ckpts/$ENVDIR/$T/seed42/DONE ]; then dep=""; elif [ -n "$tj" ]; then dep="--dependency=afterok:$tj"; else echo "$T: not trained, no training job queued (run wave 2)"; continue; fi
        echo "$T $TAG: $(s $dep --job-name=$n --export=ALL,E=$e,TS=$ts,ARM=$arm,EVI=$k $JH/hier_eval.sbatch)"; nsub=$((nsub+1)); done; done; done
  fi
done
echo; echo "submitted: $nsub job(s)"; squeue -u $USER -o "%.9i %.34j %.3t %.10M %R" 2>/dev/null
