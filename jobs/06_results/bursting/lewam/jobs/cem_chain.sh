#!/bin/bash
# Dec 9. Run ON THE NODE:  ssh NODE 'ONLY="fourroom cube scene reacher ant" bash /scratch/js16012/burst_lewam/jobs/cem_chain.sh'
# One GPU job per environment (ordinary + residual model, 3 planner seeds, packed). Skips environments that are finished,
# queued, or have no checkpoint. ACCT (default the CV course account), DRY=1.
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh; A=${ACCT:-csci_ga_2271-2026fa}
[ -n "${ONLY:-}" ] || { echo "set ONLY, e.g. ONLY=\"fourroom cube scene reacher ant\""; exit 1; }
s() { if [ -n "${DRY:-}" ]; then echo "(dry run)"; else sbatch --parsable -A $A "$@"; fi; }
echo "account $A${DRY:+   DRY RUN}"; nsub=0
for e in $ONLY; do lwrow $e || continue
  if squeue -h -u $USER -o %j 2>/dev/null | grep -qx "cem_$e"; then echo "$e: already in the queue"; continue; fi
  tags=":"; [ $e = reacher ] && tags="_o25 _hard_o25"; miss=0; have=""
  for n in ${e}_lewm ${e}_lewm_resid; do cem_ckpt $e $n >/dev/null || { echo "   $n: no checkpoint yet"; continue; }; have="$have $n"
    for t in $tags; do t=${t%:}; for sd in 42 43 44; do [ -f $H/results/$n/$EVALCFG$CEM_TAG$t/p$sd/metrics.yaml ] || miss=$((miss+1)); done; done; done
  [ -z "$have" ] && { echo "$e: BLOCKED, no single-level checkpoint"; continue; }
  [ $miss -eq 0 ] && { echo "$e: finished ($have)"; continue; }
  echo "$e: CEM evaluation of$have ($miss runs missing) $(s --job-name=cem_$e --export=ALL,E=$e,MODELS="$(echo $have)" $K/jobs/cem_eval.sbatch 2>&1)"; nsub=$((nsub+1))
done
echo "submitted: $nsub job(s)"; squeue -u $USER -o "%.9i %.22j %.3t %.10M %.10l %R" 2>/dev/null
