#!/bin/bash
# Dec 9. Prerequisites only (reads files). Run:  ssh NODE 'bash /scratch/js16012/burst_hier/jobs/hier_check.sh'     (ENVS to narrow)
source /scratch/js16012/burst_hier/jobs/hier_common.sh
echo "== node $(cat /proc/sys/kernel/hostname)  $(date '+%F %T')   free: $(df -h $S 2>/dev/null | tail -1 | awk '{print $4" of "$2}')"
echo "== code (md5 against Torch's copy of Dec 9; models/jepa.py and hierarchical_solver.py differ from Bursting's Dec 6 copy only by env-gated diagnostics hooks):"
( cd $R/h_jepa && while read m f; do [ -f $f ] && { [ "$(md5sum < $f | cut -d' ' -f1)" = "$m" ] && echo "   same     $f" || echo "   DIFFERS  $f"; } || echo "   MISSING  $f"; done < $KH/code_md5.txt )
echo "   train_l3 keeps a residual lower level's own module: $(grep -c 'factored_on_embed", False) or hasattr(base.get_level(L), "seg_d_max")' $R/h_jepa/train_l3.py) line(s) (need 1)"
for e in ${ENVS:-fourroom ant pusht cube}; do envrow2 $e || continue; echo; echo "## $e"
  for ts in 42 43 44; do hrow $e $ts; echo "lower seed $ts: $([ -f $LEWMD/DONE ] && echo "DONE ($(cut -c1-80 $LEWMD/DONE))" || echo "not finished") | object $([ -f $LEWMOBJ ] && echo present || echo missing) | cache $([ -f ${CP}_train.pt ] && [ -f ${CP}_val.pt ] && echo present || echo missing)"; done
  for VAR in resid $([ $e = fourroom ] || [ $e = cube ] && echo ord); do TS=42; lowervars
    lower_recipe >/dev/null && echo "$LN seed-42 recipe: $LEP epochs, batch $LBS (seeds 43 44 copy it)" || echo "$LN seed-42 recipe: NOT READABLE or wrong kind ($H/ckpts/$ENVDIR/$LN/seed42/config.yaml)"
    for TS in 43 44; do lowervars; echo "   $LN seed $TS: $([ -f $LD/DONE ] && echo DONE || echo "not finished") | flat $FLATCFG: $(for p in 42 43 44; do grep -h ^success_rate $LRES/p$p/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"; done; done
  echo "flat task file: $TASKDIR/$TASKFILE $([ -f $R/h_jepa/assets/eval_trajs/$TASKDIR/$TASKFILE ] && echo ok || echo MISSING) | flat config $FLATCFG $([ -f $R/h_jepa/config/eval/$FLATCFG.yaml ] && echo ok || echo MISSING)"
  echo "configs: $L2CFG $([ -f $R/h_jepa/config/train/$L2CFG.yaml ] && echo ok || echo MISSING) | $CONFIG $([ -f $R/h_jepa/config/train/$CONFIG.yaml ] && echo ok || echo MISSING)"
  echo "data: $TRAINH5.h5 $([ -f $H/$TRAINH5.h5 ] && [ "$(stat -L -c %s $H/$TRAINH5.h5)" -eq $TRAINBYTES ] && echo ok || echo NOT-OK)  $VALH5.h5 $([ -f $H/$VALH5.h5 ] && [ "$(stat -L -c %s $H/$VALH5.h5)" -eq $VALBYTES ] && echo ok || echo NOT-OK)"
  for k in $(seq 1 $(nevals)); do IFS='|' read -r EVC TAG TF OV <<< "$(evalrow $k)"; echo "evaluation $k: $EVC tag $TAG, task file $TF $([ -f $R/h_jepa/$TF ] && echo ok || echo MISSING)"; done
done
echo; echo "== Push-T path: $(pathmode pusht) $([ "$(pathmode pusht)" = full ] && echo "(training file present: lower seeds 43 44 and training seeds 42 43 44)" || echo "(pusht_expert_train.h5 missing or not 46326087680 bytes: lower seed 42 only, shipped cache, training seed 42 only)")"
for e in fourroom ant pusht cube; do echo "   $e training seeds: $(tseeds $e)"; done
hrow pusht 42; echo "   Push-T seed-42 cache: $([ -f ${CP}_train.pt ] && [ -f ${CP}_val.pt ] && echo present || echo "missing ($([ "$(pathmode pusht)" = full ] && echo "the wave-2 cache job builds it" || echo "BLOCKED: unpack burst_hier_pusht.tar and run hier_install.sh"))")"
echo "== far-goal baselines (plain lower level, seeds 43 44):"; for e in ant fourroom; do n=0; ok=0
  for arm in $ARMS; do for ts in 43 44; do T=$(basename_ $e $arm $ts)_fd2; envrow2 $e; f=$H/ckpts/$ENVDIR/$T/seed42/${T}_object.ckpt; [ -f $f ] && n=$((n+1)) && [ "$(md5sum < $f | cut -d' ' -f1)" = "$(grep " ckpts/$ENVDIR/$T/seed42/${T}_object.ckpt$" $KH/base_md5.txt | cut -d' ' -f1)" ] && ok=$((ok+1)); done; done
  echo "   $e: $n of 8 twins present, $ok equal to Torch's"; done
if command -v squeue >/dev/null 2>&1; then echo; for A in csci_ga_2271-2026fa ds_ga_1008_002-2026fa; do sacct -u $USER -A $A -S 2026-09-01 -X -n -P -o ElapsedRaw,AllocTRES | awk -F"|" -v a=$A '{g=0; if (match($2,/gres\/gpu=[0-9]+/)) g=substr($2,RSTART+9,RLENGTH-9); s+=$1*g} END{printf "%s: %.1f GPU-hours used of 300\n", a, s/3600}'; done; fi
