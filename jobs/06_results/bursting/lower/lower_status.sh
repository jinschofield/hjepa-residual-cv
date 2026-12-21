#!/bin/bash
# Dec 8. One-screen status of the lower-level runs. Run:  ssh NODE 'bash /scratch/js16012/burst_lower/jobs/lower_status.sh'
source /scratch/js16012/burst_lower/jobs/common.sh
echo "== results (planner seeds 42 43 44)"; grep -h "^RESULT" $L/tr_*lewm*.out $L/evl_*.out $L/evlh_*.out 2>/dev/null | sort -u
echo "== models"; for e in fourroom scene cube reacher ant; do envrow $e; for v in ord resid; do n=$(modelname $e $v); D=$H/ckpts/$ENVDIR/$n/seed42
  lg=$(ls -t $L/tr_${n}_[0-9]*.out 2>/dev/null | head -1)
  echo "$n: $([ -f $D/DONE ] && echo DONE || ([ -d $D/lightning_resume ] && echo "in progress or resumable" || echo "not started"))$([ -n "$lg" ] && echo " | $(basename $lg): $(tail -c 4000 $lg | tr '\r' '\n' | grep -E "Epoch|rc=|rror|missing|memory|MODEL" | tail -1 | cut -c1-140)")"; done; done
echo "== last lines"; for f in $(ls -t $L/tr_*lewm*_*.out $L/evl_*.out $L/evlh_*.out 2>/dev/null | head -8); do echo "-- $(basename $f)"; tail -c 3000 $f | tr '\r' '\n' | grep -v "^\s*$" | tail -3 | cut -c1-170; done
echo "== errors"; grep -l -E "Traceback|GPU_FAIL|out of memory|Killed|missing |BLOCKED|recipe differs|not overwriting" $L/tr_*lewm*.out $L/evl_*.out $L/evlh_*.out 2>/dev/null | head
if command -v squeue >/dev/null 2>&1; then echo "== queue"; squeue -u $USER -o "%.9i %.26j %.3t %.10M %R"
  for A in csci_ga_2271-2026fa ds_ga_1008_002-2026fa; do sacct -u $USER -A $A -S 2026-09-01 -X -n -P -o ElapsedRaw,AllocTRES | awk -F"|" -v a=$A '{g=0; if (match($2,/gres\/gpu=[0-9]+/)) g=substr($2,RSTART+9,RLENGTH-9); s+=$1*g} END{printf "%s: %.1f GPU-hours used of 300\n", a, s/3600}'; done; fi
