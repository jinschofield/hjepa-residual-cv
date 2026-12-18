#!/bin/bash
# Progress of the ID-WM jobs. Run: bash /scratch/js16012/baselines/idwm/kit/jobs/idwm_status.sh
source /scratch/js16012/baselines/idwm/kit/jobs/idwm_common.sh
squeue -u $USER -o "%.10i %.24j %.8T %.10M %.12l %R" 2>/dev/null | grep -E "JOBID|idwm" || true
[ -f $W/smoke/SMOKE_OK ] && echo "smoke: OK" || { echo "smoke: not passed"; tail -3 $W/smoke/summary.txt 2>/dev/null; }
J=$W/pusht42_v2; for f in $J/STAGE_*; do [ -f $f ] && echo "$(basename $f): $(cat $f)"; done
for m in hl ll_wide ll_narrow; do [ -f $J/$m/last.pt ] && echo "$m: $(grep -E '^(step|VAL)' $J/logs/train_$m.out 2>/dev/null | tail -1)"; done
[ -f $J/ll_select.json ] && $P -c "import json;s=json.load(open('$J/ll_select.json'));print('low level used:',s['used'],s['select_mse'])"
# measured planning cost so far (GPU seconds per solver call, three processes share the GPU) -> rough GPU-hours left for each row
for d in $J/eval/*/; do [ -f $d/solver_diag.jsonl ] && $P - "$d" <<'PY'
import json, sys, os
d = sys.argv[1]; r = [json.loads(l) for l in open(d + "/solver_diag.jsonl") if l.strip()]
hl = [x["secs"] for x in r if "hl_cost" in x]; ll = [x["secs"] for x in r if "hl_cost" not in x]
print(f"  {os.path.basename(d.rstrip('/'))}: {len(r)} solver calls, {sum(x['secs'] for x in r) / 3600:.2f} h wall in solver; "
      f"mean secs per call: HL+LL {sum(hl) / max(len(hl), 1):.1f}, LL only {sum(ll) / max(len(ll), 1):.1f}")
PY
done
for d in $J/eval/*/; do n=$(ls $d/chunks/*.json 2>/dev/null | wc -l); p=$( [ -f $d/protocol.json ] && $P -c "import json;s=json.load(open('$d/protocol.json'));print('per-step %.0f  plan-boundary %s  HL plans %s'%(s['per_step_success_rate'],s['plan_boundary_success_rate'],s['mean_hl_plans']))" ); echo "$(basename $d): chunks $n ${p}"; done 2>/dev/null
sacct -A csci_ga_2271-2026fa -X -S 2026-11-01 -n -o ElapsedRaw,AllocTRES%60 2>/dev/null | awk '/gres\/gpu=/{match($0,/gres\/gpu=[0-9]+/); g=substr($0,RSTART+9,RLENGTH-9); s+=$1*g} END{printf "CV account GPU-hours used (all jobs since Nov 1): %.1f\n", s/3600}'
