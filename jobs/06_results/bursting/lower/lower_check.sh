#!/bin/bash
# Dec 8. Reads files only (and the queue, if Slurm is on the PATH). Run:  ssh NODE 'bash /scratch/js16012/burst_lower/jobs/lower_check.sh'
source /scratch/js16012/burst_lower/jobs/common.sh
gb() { [ -f "$1" ] && stat -L -c %s "$1" | awk '{printf "%.2f GB", $1/1e9}' || echo "MISSING"; }
okb() { [ -f "$1" ] && [ "$(stat -L -c %s "$1")" -eq "$2" ] && echo "ok, same size as on Torch" || echo "NOT-OK, Torch has $2 bytes"; }
echo "== node $(cat /proc/sys/kernel/hostname)  $(date '+%F %T')"
echo "== python: $([ -x $P ] && echo present || echo MISSING)   code: $([ -f $R/h_jepa/main_hjepa.py ] && echo present || echo MISSING)   residual switch in code: $(grep -c "factored_on_embed" $R/h_jepa/hjepa_utils.py 2>/dev/null) lines"
echo "== free space: $(df -h $S 2>/dev/null | tail -1 | awk '{print $4" free of "$2" ("$5" used)"}')"
T=$R/h_jepa/assets/eval_trajs; echo "== task folder $T is $([ -L $T ] && echo "a link to $(readlink $T)" || ([ -d $T ] && echo "a real folder" || echo MISSING))"
for e in fourroom scene cube reacher ant; do envrow $e; echo; echo "## $e"
  echo "config: train $([ -f $R/h_jepa/config/train/$CONFIG.yaml ] && echo ok || echo MISSING), base $([ -f $R/h_jepa/config/train/base/$ENVDIR.yaml ] && echo ok || echo MISSING), eval $([ -f $R/h_jepa/config/eval/$FLATCFG.yaml ] && echo ok || echo MISSING)"
  echo "training data: $TRAINH5.h5 $(gb $H/$TRAINH5.h5) [$(okb $H/$TRAINH5.h5 $TRAINBYTES)]   $VALH5.h5 $(gb $H/$VALH5.h5) [$(okb $H/$VALH5.h5 $VALBYTES)]"
  echo "task file: $TASKDIR/$TASKFILE $([ -f $T/$TASKDIR/$TASKFILE ] && echo ok || ([ -f $K/eval_trajs/$TASKDIR/$TASKFILE ] && echo "missing here; the chain installs it from the bundle" || echo MISSING))"
  for v in ord resid; do n=$(modelname $e $v); D=$H/ckpts/$ENVDIR/$n/seed42
    st="not started"; [ -d $D ] && st="started"; [ -d $D/lightning_resume ] && st="resumable"; [ -f $D/DONE ] && st="DONE ($(cut -c1-60 $D/DONE))"
    ep=$(ls $D/*_epoch_*_object.ckpt 2>/dev/null | wc -l); rs=$(for s in 42 43 44; do grep -h ^success_rate $H/results/$n/$FLATCFG/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)
    echo "model $n: $st; epoch checkpoints $ep; recipe $([ -f $D/RECIPE.txt ] && cat $D/RECIPE.txt || echo "not recorded"); alone ($FLATCFG): ${rs:-no result}"
    lg=$(ls -t $L/tr_${n}_[0-9]*.out 2>/dev/null | head -1); [ -n "$lg" ] && echo "   last log $(basename $lg): $(tail -c 4000 $lg | tr '\r' '\n' | grep -E "Epoch|rc=|rror|missing|memory" | tail -1 | cut -c1-150)"
  done
done
echo; echo "== other lower-level results in the logs"; grep -h "^RESULT" $L/*.out 2>/dev/null | grep -E "lewm" | sort -u
echo "== shims for software rendering: $([ -d $S/burst_reacher/shims/osmesa_shim ] && echo present || echo missing)   Reacher evaluation job: $([ -f $S/burst_reacher/jobs/b_eval2.sbatch ] && echo present || echo MISSING)"
if command -v squeue >/dev/null 2>&1; then echo "== queue"; squeue -u $USER -o "%.9i %.26j %.3t %.10M %R"
  for A in csci_ga_2271-2026fa ds_ga_1008_002-2026fa; do sacct -u $USER -A $A -S 2026-09-01 -X -n -P -o ElapsedRaw,AllocTRES | awk -F"|" -v a=$A '{g=0; if (match($2,/gres\/gpu=[0-9]+/)) g=substr($2,RSTART+9,RLENGTH-9); s+=$1*g} END{printf "%s: %.1f GPU-hours used of 300\n", a, s/3600}'; done
else echo "== queue: Slurm is not on the PATH here (run this through ssh to the node)"; fi
