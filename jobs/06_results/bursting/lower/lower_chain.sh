#!/bin/bash
# Dec 8. Run ON THE NODE:  ssh NODE 'ONLY="fourroom_lewm" bash /scratch/js16012/burst_lower/jobs/lower_chain.sh'
# Submits the single-level lower levels that are missing: ordinary and residual per environment, each trained and then evaluated alone.
# ONLY = model names to consider (default: all ten). DRY=1 prints without submitting. ACCT = course account. ANT_EPOCHS etc. override epochs.
# Nothing is submitted for a model that is finished and evaluated, that has a job in the queue, or whose training data is not here.
source /scratch/js16012/burst_lower/jobs/common.sh; J=$K/jobs; A=${ACCT:-csci_ga_2271-2026fa}
s() { if [ -n "${DRY:-}" ]; then echo "(dry run)"; else sbatch --parsable -A $A "$@"; fi; }
echo "account $A${DRY:+   DRY RUN}"; T=$R/h_jepa/assets/eval_trajs; nsub=0
for e in fourroom scene cube reacher ant; do envrow $e
  for v in ord resid; do n=$(modelname $e $v); D=$H/ckpts/$ENVDIR/$n/seed42
    [ -n "${ONLY:-}" ] && ! echo " $ONLY " | grep -q " $n " && continue
    if squeue -h -u $USER -o %j 2>/dev/null | grep -qx -E "(tr|evl|evlh)_$n"; then echo "$n: already in the queue"; continue; fi
    have=$(for s in 42 43 44; do [ -f $H/results/$n/$FLATCFG/p$s/metrics.yaml ] && echo x; done | wc -l)
    up=$(echo $e | tr a-z A-Z)_EPOCHS; ep=${!up:-$DEF_EPOCHS}
    if [ ! -f $D/DONE ]; then
      [ -f $H/$TRAINH5.h5 ] && [ "$(stat -L -c %s $H/$TRAINH5.h5)" -eq $TRAINBYTES ] && [ -f $H/$VALH5.h5 ] && [ "$(stat -L -c %s $H/$VALH5.h5)" -eq $VALBYTES ] || { echo "$n: BLOCKED, training data not complete ($TRAINH5.h5, $VALH5.h5)"; continue; }
    fi
    if [ $e != reacher ] && [ ! -f $T/$TASKDIR/$TASKFILE ]; then
      [ -f $K/eval_trajs/$TASKDIR/$TASKFILE ] || { echo "$n: BLOCKED, task file $TASKDIR/$TASKFILE is neither here nor in the bundle"; continue; }
      [ -n "${DRY:-}" ] || { mkdir -p $T/$TASKDIR && cp -n $K/eval_trajs/$TASKDIR/$TASKFILE $T/$TASKDIR/ && echo "installed task file $TASKDIR/$TASKFILE"; }
    fi
    if [ $e = reacher ]; then        # Reacher: train here, evaluate with the Dec 6 job at both tolerances and goal offsets 25, 50, 100
      E2=$S/burst_reacher/jobs/b_eval2.sbatch; dep=""
      if [ ! -f $D/DONE ]; then j=$(s --job-name=tr_$n --export=ALL,E=$e,VAR=$v,EPOCHS=$ep,EVAL=0 $J/b_lower.sbatch); echo "$n: training $j ($ep epochs)"; nsub=$((nsub+1)); [ -n "${DRY:-}" ] || dep="--dependency=afterok:$j"; fi
      [ -f $E2 ] || { echo "$n: no evaluation submitted, $E2 is missing"; continue; }
      [ -f $H/results/$n/reacher_flat_o25/p44/metrics.yaml ] || { echo "$n: alone, standard tolerance $(s $dep --job-name=evl_$n --export=ALL,MODE=lewm,FULL=$n $E2)"; nsub=$((nsub+1)); }
      [ -f $H/results/$n/reacher_flat_hard_o25/p44/metrics.yaml ] || { echo "$n: alone, hard tolerance $(s $dep --job-name=evlh_$n --export=ALL,MODE=lewm,FULL=$n,REACHER_QPOS_TOL=0.015,RTAG=_hard $E2)"; nsub=$((nsub+1)); }
    elif [ ! -f $D/DONE ]; then echo "$n: training then evaluation $(s --job-name=tr_$n --export=ALL,E=$e,VAR=$v,EPOCHS=$ep $J/b_lower.sbatch) ($ep epochs)"; nsub=$((nsub+1))
    elif [ $have -lt 3 ]; then echo "$n: trained, evaluation $(s --job-name=evl_$n --export=ALL,E=$e,VAR=$v $J/b_lower_eval.sbatch)"; nsub=$((nsub+1))
    else echo "$n: finished and evaluated"; fi
  done
done
echo "submitted: $nsub job(s)"; squeue -u $USER -o "%.9i %.26j %.3t %.10M %R"
