#!/bin/bash
# Dec 9. Run ON THE NODE:  ssh NODE 'ONLY="dinowm:pusht" bash /scratch/js16012/burst_lewam/jobs/sw_chain.sh'
# Non-goal-conditioned world models trained with stable-worldmodel 0.1.1, then our tasks. ONLY = METHOD:ENV items:
#   dinowm:pusht   pldm:fourroom   pldm:ant      One GPU job each (trains, then evaluates). DL account by default.
# Skips items that are finished, queued, or whose training file is missing. ACCT, DRY=1.
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh; A=${ACCT:-ds_ga_1008_002-2026fa}
[ -n "${ONLY:-}" ] || { echo 'set ONLY, e.g. ONLY="dinowm:pusht" (then "pldm:fourroom pldm:ant")'; exit 1; }
s() { if [ -n "${DRY:-}" ]; then echo "(dry run)"; else sbatch --parsable -A $A "$@"; fi; }
echo "account $A${DRY:+   DRY RUN}"; nsub=0
for it in $ONLY; do m=${it%%:*}; e=${it##*:}; lwrow $e || continue; run=${m}_$e
  case $m in dinowm) pls="cem_lewm";; pldm) pls="cem_lewm ours";; *) echo "$it: unknown method"; continue;; esac
  if squeue -h -u $USER -o %j 2>/dev/null | grep -qx "sw_$run"; then echo "$it: already in the queue"; continue; fi
  miss=0; for pl in $pls; do for sd in 42 43 44; do [ -f $H/results/$run/${EVALCFG}_$pl/p$sd/metrics.yaml ] || miss=$((miss+1)); done; done
  [ $miss -eq 0 ] && { echo "$it: finished"; continue; }
  [ -f $H/$TRAINH5.h5 ] && [ "$(stat -L -c %s $H/$TRAINH5.h5)" -eq $TRAINBYTES ] || { echo "$it: BLOCKED, $TRAINH5.h5 missing or incomplete (Push-T: copy the .zst from Torch and run sw_pusht_data.sbatch)"; continue; }
  echo "$it: $( [ -f $S/baselines/swm011/home/checkpoints/$run/DONE ] && echo evaluation || echo "training then evaluation") $(s --job-name=sw_$run --export=ALL,E=$e,METHOD=$m $K/jobs/sw_train.sbatch)"; nsub=$((nsub+1))
done
echo "submitted: $nsub job(s)"; squeue -u $USER -o "%.9i %.22j %.3t %.10M %.10l %R" 2>/dev/null
