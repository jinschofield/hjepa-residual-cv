#!/bin/bash
# Dec 11 (distance kit). Reads files only: hook, smoke, caches, heads (validation numbers), results per unit, queue.
source /scratch/js16012/burst_dist/jobs/dist_common.sh || exit 9
echo "hook: $(patched && echo present || echo ABSENT)   smoke: $([ -f $KD/SMOKE_OK ] && cat $KD/SMOKE_OK || echo 'not passed')"
for u in $(train_units); do IFS=: read -r e t <<< "$u"; drow $e $t; echo "== $e s$t ($FULL)  caches: $([ -f $ZTR ] && echo train) $([ -f $ZVA ] && echo val)"
  for k in $KINDS; do j=$(headpath $k).json; [ -f $j ] && $P -c "import json,sys; m=json.load(open(sys.argv[1])); v=m['val']; print(f\"  head {m['kind']}: {m['steps_done']} steps {m['train_seconds']/3600:.2f} h | spearman head {v['spearman_head_vs_steps']:.3f} latent {v['spearman_latent_vs_steps']:.3f} | flat N8 head {v.get('flat_N8',{}).get('head_cost_share_one_step_before','-')} latent {v.get('flat_N8',{}).get('latent_cost_share_one_step_before','-')}\")" $j || echo "  head $k: -"; done
  for i in 1 2; do IFS='|' read -r EVC TAG TF OV <<< "$(devalrow $i)"; for k in $KINDS; do od=$H/results/$TWIN/$(dtag $TAG $k)
    echo "  $TAG $k: $(for s in 42 43 44; do grep -h ^success_rate $od/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}' || true; done)"; done; done; done
squeue -u $USER -o "%.10i %.22j %.8T %.10M %.9l %R" 2>/dev/null | grep -E "JOBID|dsmoke|dtr_|dev[12]_" || true
