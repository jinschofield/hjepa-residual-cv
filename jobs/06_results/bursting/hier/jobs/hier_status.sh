#!/bin/bash
# Dec 9. One-screen status of the rlb runs. Run:  ssh NODE 'bash /scratch/js16012/burst_hier/jobs/hier_status.sh'
source /scratch/js16012/burst_hier/jobs/hier_common.sh
for e in ${ENVS:-fourroom ant pusht cube}; do envrow2 $e || continue; echo "## $e"
  for VAR in resid $([ $e = fourroom ] || [ $e = cube ] && echo ord); do for TS in 43 44; do lowervars; echo "$LN seed $TS: $([ -f $LD/DONE ] && echo DONE || ([ -d $LD/lightning_resume ] && echo "training ($(ls $LD/*_epoch_*_object.ckpt 2>/dev/null | wc -l) epochs)" || echo "not started")) | flat: $(for p in 42 43 44; do grep -h ^success_rate $LRES/p$p/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"; done; done
  for ts in 42 43 44; do hrow $e $ts; echo "lower seed $ts: $([ -f $LEWMD/DONE ] && echo DONE || ([ -d $LEWMD/lightning_resume ] && echo "in progress ($(ls $LEWMD/*_epoch_*_object.ckpt 2>/dev/null | wc -l) epochs)" || echo "not started")) | cache $([ -f ${CP}_train.pt ] && echo yes || echo no) | check: $(tail -1 $H/ckpts/$ENVDIR/${e}_rlb_s${ts}_VERIFY.txt 2>/dev/null || echo "not run")"; done
  for arm in $ARMS; do for ts in $(tseeds $e); do F=$(armname $e $arm $ts); D=$H/ckpts/$ENVDIR/$F/seed42; r=""
    for k in $(seq 1 $(nevals)); do IFS='|' read -r EVC TAG TF OV <<< "$(evalrow $k)"; r="$r | $TAG: $(for p in 42 43 44; do grep -h ^success_rate $H/results/${F}_fd2/$TAG/p$p/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"; done
    echo "  $F: $([ -f $D/DONE ] && echo DONE || ([ -f $D/resume.pt ] && echo "training ($(ls $D/*_epoch_*_object.ckpt 2>/dev/null | wc -l)/5 epochs)" || echo "not started"))$r"; done; done
  grep -h "^FAIL" $H/ckpts/$ENVDIR/${e}_rlb_s*_VERIFY.txt 2>/dev/null | cut -c1-200
done
echo "## far-goal baselines (plain lower level)"; for e in ant fourroom; do hrow $e 42; IFS='|' read -r EVC TAG TF OV <<< "$(evalrow 2)"
  for arm in $ARMS; do for ts in 43 44; do T=$(basename_ $e $arm $ts)_fd2; echo "  $T $TAG: $(for p in 42 43 44; do grep -h ^success_rate $H/results/$T/$TAG/p$p/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"; done; done; done
echo "== last lines"; for f in $(ls -t $L/hl_*.out $L/hc_*.out $L/ht_*.out $L/he_*.out $L/hb_*.out 2>/dev/null | head -6); do echo "-- $(basename $f)"; tail -c 3000 $f | tr '\r' '\n' | grep -v "^\s*$" | tail -3 | cut -c1-200; done
echo "== errors"; grep -l -E "Traceback|GPU_FAIL|out of memory|Killed|BLOCKED|^FAIL |CONFIG DIFFERS" $L/hl_*.out $L/hc_*.out $L/ht_*.out $L/he_*.out $L/hb_*.out 2>/dev/null | head
if command -v squeue >/dev/null 2>&1; then echo "== queue"; squeue -u $USER -o "%.9i %.34j %.3t %.10M %R"
  for A in csci_ga_2271-2026fa ds_ga_1008_002-2026fa; do sacct -u $USER -A $A -S 2026-09-01 -X -n -P -o ElapsedRaw,AllocTRES | awk -F"|" -v a=$A '{g=0; if (match($2,/gres\/gpu=[0-9]+/)) g=substr($2,RSTART+9,RLENGTH-9); s+=$1*g} END{printf "%s: %.1f GPU-hours used of 300\n", a, s/3600}'; done; fi
