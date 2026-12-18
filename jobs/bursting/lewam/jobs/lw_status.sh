#!/bin/bash
# Dec 9. One-screen status of the LeWAM baseline. Run:  ssh NODE 'bash /scratch/js16012/burst_lewam/jobs/lw_status.sh'
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh
echo "== results (success %, planner seeds 42 43 44)"
for METHOD in lewam gcbc; do for e in pusht fourroom cube reacher scene ant; do lwrow $e; method_row $e; for t in "" _o25 _hard_o25; do
  r=$(for sd in 42 43 44; do grep -h ^success_rate $(resdir $e $EVALCFG "$t" $sd)/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)
  [ -n "$r" ] && echo "${MPFX}_$e $EVALCFG$t: $r"; done; done; done
echo "== training (epoch lines give seconds per epoch: divide by the batches per epoch for seconds per step)"
for METHOD in lewam gcbc; do for e in pusht fourroom cube reacher scene ant; do lwrow $e; method_row $e; D=$CK/$RUN; [ $e = pusht ] && [ $METHOD = lewam ] && continue
  st="not started"; [ -f $D/lewam_full.pt ] && st="in progress or resumable"; [ -f $D/DONE ] && st="DONE"; [ -f $D/collapse_killed ] && st="COLLAPSE STOP: $(cat $D/collapse_killed)"
  lg=$(ls -t $D/train_*.log 2>/dev/null | head -1)
  echo "$METHOD $e: $st$([ -f $D/RECIPE.txt ] && echo " | $(cat $D/RECIPE.txt)")"
  [ -n "$lg" ] && grep -E "^\[lewam\] ep " $lg | tail -2 | cut -c1-200 | sed 's/^/    /'
done; done
echo "== HIQL"; for e in ant cube scene; do lwrow $e; D=$S/baselines/hiql_port/runs/hiql_$e
  r=$(for sd in 42 43 44; do grep -h ^success_rate $H/results/hiql_$e/$EVALCFG/p$sd/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)
  echo "hiql $e: cache $([ -f $H/hiql_cache/$e/meta.json ] && echo built || echo none); $([ -f $D/DONE ] && echo trained || ([ -f $D/hiql_full.pt ] && echo "in progress" || echo "not started")); results ${r:-none}"
  [ -f $D/train.log ] && grep "^\[hiql\] step" $D/train.log | tail -1 | cut -c1-200 | sed 's/^/    /'; done
echo "== last log lines"; for f in $(ls -t $L/[lgch][wceq]*_*.out 2>/dev/null | head -6); do echo "-- $(basename $f)"; tail -c 3000 $f | grep -v "^\s*$" | tail -3 | cut -c1-200; done
echo "== errors"; grep -l -E "Traceback|out of memory|Killed|missing |BLOCKED|recipe differs|COLLAPSE" $L/[lgch][wceq]*_*.out 2>/dev/null | head
if command -v squeue >/dev/null 2>&1; then echo "== queue"; squeue -u $USER -o "%.9i %.22j %.3t %.10M %.10l %R"
  for A in csci_ga_2271-2026fa ds_ga_1008_002-2026fa; do sacct -u $USER -A $A -S 2026-09-01 -X -n -P -o ElapsedRaw,AllocTRES | awk -F"|" -v a=$A '{g=0; if (match($2,/gres\/gpu=[0-9]+/)) g=substr($2,RSTART+9,RLENGTH-9); s+=$1*g} END{printf "%s: %.1f GPU-hours used of 300\n", a, s/3600}'; done; fi
