#!/bin/bash
# Dec 9. Run ON THE NODE before the first submission:  ssh NODE 'bash /scratch/js16012/burst_lewam/jobs/lw_check.sh'
# Reads files only (plus `sbatch --test-only`, which submits nothing). SPLIT=0 skips the data-split check (about 3-6 minutes).
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh
okb() { [ -f "$1" ] && { [ "$(stat -L -c %s "$1")" -eq "$2" ] && echo "ok" || echo "SIZE DIFFERS from Torch ($2)"; } || echo "not here"; }
echo "== node $(cat /proc/sys/kernel/hostname)  $(date '+%F %T')"
echo "== python $P: $([ -x $P ] && $P -c 'import torch,h5py,hdf5plugin,hydra,timm;print("torch",torch.__version__,"ok")' 2>&1 | tail -1 || echo MISSING)"
echo "== LeWAM code: $([ -f $LW/scripts/train_lewam.py ] && (cd $LW; echo "present, $(cat COMMIT 2>/dev/null)") || echo MISSING)"
echo "== port: adapter $([ -f $PORT/eval_lewam_on_hjepa_tasks.py ] && echo ok || echo MISSING), trainer wrapper $([ -f $PORT/train_lewam_ours.py ] && echo ok || echo MISSING), upsampling $([ -f $PORT/lewam_ours.py ] && echo ok || echo MISSING)"
echo "== released Push-T checkpoint: $(cd $CK/lewam-pusht 2>/dev/null && sha256sum lewam_best.pt | cut -c1-16) (expected e649a703b224e414)"
PE=$R/h_jepa/planning_eval.py
echo "== our harness: $([ -f $PE ] && echo "planning_eval.py present; functions the adapter replaces: $(grep -c -E '^def (_build_policy|_build_eval_process_from_policy_normalizer|run_planning_eval)\(' $PE)/3; per-chunk reseed line: $(grep -c HJEPA_WPLOG_CHUNK $PE)" || echo MISSING)"
T=$R/h_jepa/assets/eval_trajs; echo "== task folder $T is $([ -L $T ] && echo "a link to $(readlink $T)" || ([ -d $T ] && echo "a real folder" || echo MISSING))"
echo "== GL shims for software rendering: $([ -d $S/burst_reacher/shims/osmesa_shim ] && echo present || echo missing)"
echo "== free space: $(df -h $S 2>/dev/null | tail -1 | awk '{print $4" free of "$2}')"
for e in pusht fourroom cube reacher scene ant; do lwrow $e
  echo "-- $e: train $TRAINH5.h5 [$(okb $H/$TRAINH5.h5 $TRAINBYTES)]  val $VALH5.h5 [$(okb $H/$VALH5.h5 $VALBYTES)]  tasks $TASKDIR/$TASKFILE [$([ -f $T/$TASKDIR/$TASKFILE ] && echo ok || ([ -f $K/eval_trajs/$TASKDIR/$TASKFILE ] && echo "in bundle, installed at first evaluation" || echo MISSING))]  eval config [$([ -f $R/h_jepa/config/eval/$EVALCFG.yaml ] && echo ok || echo MISSING)]"
done
echo "== single-level models for LeWM+CEM (Bursting-trained, else bundle copy):"
for e in pusht fourroom cube reacher scene ant; do echo "   $e: $(for n in ${e}_lewm ${e}_lewm_resid; do c=$(cem_ckpt $e $n) && echo -n "$n ok  " || echo -n "$n MISSING  "; done)"; done
echo "== partition and account (test only, nothing is queued):"
for a in ds_ga_1008_002-2026fa csci_ga_2271-2026fa; do echo "   $a: $(sbatch --test-only -A $a -p c12m85-a100-1 --gres=gpu:1 -c 12 --mem=80G -t 12:00:00 --wrap=true 2>&1 | tail -1 | cut -c1-120)"; done
if [ "${SPLIT:-1}" = 1 ]; then
  echo "== data split (training file vs our tasks; fingerprints compared with Torch's)"
  cd $R/h_jepa && $P -W ignore $PORT/check_splits.py --ref $PORT/split_hashes_torch.json --out $L/split_check_$(date +%m%d_%H%M).json 2>&1 | grep -v -i warn
fi
echo "== GPU-hours used:"; for A in csci_ga_2271-2026fa ds_ga_1008_002-2026fa; do sacct -u $USER -A $A -S 2026-09-01 -X -n -P -o ElapsedRaw,AllocTRES 2>/dev/null | awk -F"|" -v a=$A '{g=0; if (match($2,/gres\/gpu=[0-9]+/)) g=substr($2,RSTART+9,RLENGTH-9); s+=$1*g} END{printf "   %s: %.1f of 300\n", a, s/3600}'; done
