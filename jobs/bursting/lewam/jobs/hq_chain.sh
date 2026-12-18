#!/bin/bash
# Dec 9. Run ON THE NODE:  ssh NODE 'ONLY="scene" bash /scratch/js16012/burst_lewam/jobs/hq_chain.sh'
# One GPU job per environment (ant | cube | scene): builds the cache if needed, trains (resumes), evaluates. Skips finished
# or queued environments. ACCT (default the DL course account), DRY=1.
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh; A=${ACCT:-ds_ga_1008_002-2026fa}
[ -n "${ONLY:-}" ] || { echo "set ONLY, e.g. ONLY=\"scene\" (then \"cube ant\")"; exit 1; }
s() { if [ -n "${DRY:-}" ]; then echo "(dry run)"; else sbatch --parsable -A $A "$@"; fi; }
echo "account $A${DRY:+   DRY RUN}"; nsub=0
for e in $ONLY; do lwrow $e || continue
  if squeue -h -u $USER -o %j 2>/dev/null | grep -qx "hq_$e"; then echo "$e: already in the queue"; continue; fi
  miss=0; for sd in 42 43 44; do [ -f $H/results/hiql_$e/$EVALCFG/p$sd/metrics.yaml ] || miss=$((miss+1)); done
  [ $miss -eq 0 ] && { echo "$e: finished"; continue; }
  [ -f $H/$TRAINH5.h5 ] || { echo "$e: BLOCKED, $TRAINH5.h5 missing"; continue; }
  echo "$e: HIQL $( [ -f $S/baselines/hiql_port/runs/hiql_$e/DONE ] && echo "evaluation" || echo "training then evaluation") $(s --job-name=hq_$e --export=ALL,E=$e $K/jobs/hq_train.sbatch)"; nsub=$((nsub+1))
done
echo "submitted: $nsub job(s)"; squeue -u $USER -o "%.9i %.22j %.3t %.10M %.10l %R" 2>/dev/null
