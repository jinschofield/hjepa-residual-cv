#!/bin/bash
# Dec 9. Run ON THE NODE:  ssh NODE 'ONLY="pusht" bash /scratch/js16012/burst_lewam/jobs/lw_chain.sh'
# Submits what is missing for the environments named in ONLY (required; nothing is submitted without it):
#   pusht            -> one evaluation job of the released checkpoint (no training)
#   fourroom, cube, reacher, scene, ant -> one training job (it evaluates at the end); if trained but not evaluated, an evaluation job
# Nothing is submitted for an environment that is finished, has a job in the queue, or whose data is missing.
# METHOD = lewam (default) | gcbc (GCBC trains on every environment, Push-T included). DRY=1 prints without submitting. ACCT = account (default the DL course account). SPE = batches per epoch (default in common).
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh; J=$K/jobs; A=${ACCT:-ds_ga_1008_002-2026fa}
[ -n "${ONLY:-}" ] || { echo "set ONLY, e.g. ONLY=\"pusht\" or ONLY=\"fourroom\" (ask-first: one environment at a time)"; exit 1; }
s() { if [ -n "${DRY:-}" ]; then echo "(dry run)"; else sbatch --parsable -A $A "$@"; fi; }
echo "account $A${DRY:+   DRY RUN}"; nsub=0
method_row x >/dev/null || exit 1; echo "method $METHOD"
for e in $ONLY; do lwrow $e || continue; method_row $e; D=$CK/$RUN
  if squeue -h -u $USER -o %j 2>/dev/null | grep -qx -E "${JPFX}(tr|ev)_$e"; then echo "$e: already in the queue"; continue; fi
  tags=""; [ $e = reacher ] && tags="_o25 _hard_o25"; have=0; need=0
  for t in ${tags:-NONE}; do [ $t = NONE ] && t=""; for sd in 42 43 44; do need=$((need+1)); [ -f $(resdir $e $EVALCFG "$t" $sd)/metrics.yaml ] && have=$((have+1)); done; done
  if [ $e = pusht ] && [ $METHOD = lewam ]; then
    [ -f $D/lewam_best.pt ] || { echo "pusht: BLOCKED, released checkpoint $D/lewam_best.pt is missing"; continue; }
    [ $have -ge $need ] && { echo "pusht: finished and evaluated"; continue; }
    echo "pusht: evaluation of the released checkpoint $(s --job-name=lwev_pusht --export=ALL,E=pusht,METHOD=lewam $J/lw_eval.sbatch)"; nsub=$((nsub+1)); continue
  fi
  if [ ! -f $D/DONE ]; then
    [ -f $H/$TRAINH5.h5 ] && [ "$(stat -L -c %s $H/$TRAINH5.h5)" -eq $TRAINBYTES ] || { echo "$e: BLOCKED, training data $TRAINH5.h5 missing or of another size"; continue; }
    echo "$e: training then evaluation $(s --job-name=${JPFX}tr_$e --export=ALL,E=$e,METHOD=$METHOD,SPE=${SPE:-$SPE_DEFAULT} $J/lw_train.sbatch) (${SPE:-$SPE_DEFAULT} batches x 50 epochs)"; nsub=$((nsub+1))
  elif [ $have -lt $need ]; then echo "$e: trained, evaluation $(s --job-name=${JPFX}ev_$e --export=ALL,E=$e,METHOD=$METHOD $J/lw_eval.sbatch)"; nsub=$((nsub+1))
  else echo "$e: finished and evaluated"; fi
done
echo "submitted: $nsub job(s)"; squeue -u $USER -o "%.9i %.22j %.3t %.10M %.10l %R" 2>/dev/null
