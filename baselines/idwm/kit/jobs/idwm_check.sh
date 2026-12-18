#!/bin/bash
# Prerequisites for the ID-WM jobs (light: file checks and greps only). Run: bash /scratch/js16012/baselines/idwm/kit/jobs/idwm_check.sh
source /scratch/js16012/baselines/idwm/kit/jobs/idwm_common.sh
ok() { echo "OK      $*"; }; bad() { echo "BLOCKED $*"; }
[ -x $P ] && ok "python $P" || bad "no python at $P"
[ -f $VAE/diffusion_pytorch_model.safetensors ] && [ -f $VAE/config.json ] && ok "SD-VAE weights in $VAE ($(du -sh $VAE | cut -f1))" || bad "SD-VAE weights missing in $VAE (PASTE.txt step 2)"
[ -f $VALH5 ] && ok "validation file $VALH5" || bad "no $VALH5"
if [ -f $TRAINH5 ] && [ "$(stat -L -c %s $TRAINH5)" -eq $TRAINBYTES ]; then ok "training file $TRAINH5 (full, $TRAINBYTES bytes)"
else bad "training file $TRAINH5 missing or not the 46 GB pixel file (size $(stat -L -c %s $TRAINH5 2>/dev/null || echo none)); the GPU job needs it (DESIGN.md, data)"; fi
[ -f $REF75 ] && ok "task file $REF75" || bad "no $REF75"
for d in 25 50; do [ -f $TASKS/goal_offset_${d}_val.pt ] && ok "task file d=$d" || echo "PENDING task file d=$d (made by the smoke job)"; done
grep -q '"proprio"' $R/stable_worldmodel/envs/pusht/env.py 2>/dev/null || grep -q "'proprio'" $R/stable_worldmodel/envs/pusht/env.py && ok "Push-T env exposes proprio (DINO-WM low level)" || bad "Push-T env has no proprio key"
[ -f $R/h_jepa/config/eval/pusht_flat.yaml ] && ok "pusht_flat.yaml (task-file recipe)" || bad "no $R/h_jepa/config/eval/pusht_flat.yaml (task files d=25/50)"
grep -q HJEPA_TRACE_STATE $R/stable_worldmodel/world.py && ok "state traces in World (HJEPA_TRACE_STATE)" || bad "stable_worldmodel/world.py has no HJEPA_TRACE_STATE (plan-boundary metric impossible)"
for fn in _run_chunked_eval _build_policy _build_eval_process_from_policy_normalizer img_transform load_model _drop_levels_above_model; do
  grep -q "def $fn" $R/h_jepa/planning_eval.py && ok "planning_eval.$fn" || bad "planning_eval.py lacks $fn"; done
[ -f $W/smoke/SMOKE_OK ] && ok "smoke job passed ($(cat $W/smoke/SMOKE_OK))" || echo "PENDING smoke job"
