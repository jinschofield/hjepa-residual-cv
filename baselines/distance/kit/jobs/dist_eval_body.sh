# Dec 11. Body of dist_eval.sbatch. EUNITS = "env:seed:kind:evi" list ('+' or blank separated), run ONE AFTER ANOTHER in this job (the chain
# packs units so that the estimated sum stays under 10 h). Each unit: the plain model's held-length-2 twin (training seed `seed`) plans with
# the learned distance added to its goal score (DISTCOST, weight 1, scaled to equal the latent cost at the search start, exactly as POSCOST);
# planner seeds 42 43 44 as three processes on ONE GPU; then the compute-ledger row. evi 1 = normal goals, 2 = far goals.
# SMOKE=1: smoke heads, 2 tasks, planner seed 42. Idempotent per planner seed (metrics.yaml present = done); a requeued job resumes.
source ${DIST_COMMON:-/scratch/js16012/burst_dist/jobs/dist_common.sh} || exit 9
cd $R/h_jepa; SECONDS=0; patched || { echo "BLOCKED: hierarchical_solver.py has no DISTCOST hook (PASTE block 3)"; exit 8; }
[ "${HJEPA_DEVICE:-cuda}" = cpu ] || gl_pick
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
run_unit() {
  local e t KIND EVI; IFS=: read -r e t KIND EVI <<< "$1"; drow $e $t || return 9; IFS='|' read -r EVC TAG TF OV <<< "$(devalrow $EVI)"; [ -n "$EVC" ] || { echo "no evaluation $EVI for $e"; return 9; }
  local HP=$(headpath $KIND) OUTTAG=$(dtag $TAG $KIND) T0=$SECONDS
  stage "$1 | $TWIN + $KIND distance | $EVC | tag $OUTTAG | overrides [${OV//,/ }] | node $(cat /proc/sys/kernel/hostname 2>/dev/null)"
  [ -f $HP ] || { echo "BLOCKED: head $HP missing (dist_train makes it)"; return 3; }
  md5check "ckpts/$ENVDIR/$TWIN/\|$TF\|config/eval/$EVC.yaml" || { echo "BLOCKED: inputs differ from Torch's"; return 5; }
  local want have
  want=$($P -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['enc_hash'])" $HP 2>/dev/null)
  have=$(CUDA_VISIBLE_DEVICES= $P -c "import sys; sys.path.insert(0, '$CODE'); import build_cache as B, torch; print(B.enc_hash(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get_level(2)))" $TWINOBJ 2>/dev/null)
  [ -n "$want" ] && [ "$want" = "$have" ] && echo "ENC OK head trained on this twin's level-2 encoder ($have)" || { echo "BLOCKED: head encoder hash ${want:-?} vs twin ${have:-?}"; return 4; }
  local X="" PS=${PSEEDS:-$([ -n "${SMOKE:-}" ] && echo 42 || echo "42 43 44")}; [ -n "${SMOKE:-}" ] && X="eval.num_eval=2"
  local pids="" s o rc=0
  for s in $PS; do o=$H/results/$TWIN/$OUTTAG/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
    ( export DISTCOST=$HP DISTCOST_KIND=$KIND DISTCOST_W=${DISTCOST_W:-1} DISTCOST_POW=${DISTCOST_POW:-2} DISTCOST_LIB=$CODE/heads.py
      for attempt in 1 2 3; do OMP_NUM_THREADS=${THREADS:-4} $P eval.py --config-name $EVC policy=$TWINOBJ seed=$s output.dir=$o ${OV//,/ } $X ${EVAL_EXTRA:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" \
        | grep --line-buffered -E "success_rate|distance (cost|head)|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$e s$t $KIND p$s] /" | cut -c1-300; r=${PIPESTATUS[0]}; [ $r -ne 134 ] && break; done; exit $r ) & pids="$pids $!"; done
  for p in $pids; do wait $p || rc=1; done
  for s in $PS; do [ -f $H/results/$TWIN/$OUTTAG/p$s/metrics.yaml ] || rc=1; done
  echo "RESULT $TWIN $OUTTAG: $(for s in $PS; do grep -h ^success_rate $H/results/$TWIN/$OUTTAG/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)| unit $((SECONDS - T0))s"
  [ $rc = 0 ] && { CUDA_VISIBLE_DEVICES= $P $CODE/ledger.py --model $TWINOBJ --run $H/results/$TWIN/$OUTTAG --head $HP --method $KIND --out $H/results/$TWIN/$OUTTAG/ledger.json 2>&1 | grep -E "LEDGER|not counted|rror" | cut -c1-400; }
  return $rc
}
rc=0; for u in $(echo ${EUNITS:?} | tr "+" " "); do run_unit $u || rc=1; done; kill $mon 2>/dev/null
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
