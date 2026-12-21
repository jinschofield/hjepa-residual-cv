#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 13 T2G study (adapted from llqrl/eval.sbatch): FULL's _fd2 twin plans with a learned-distance head, three planner seeds on ONE GPU.
# FULL, KIND (t2g|qrl), EVALCFG, TAG (default EVALCFG), OVERRIDES (space-separated). Cost mode per kind:
#   t2g -> DISTCOST_ONLY=1, POW=1 (T2G replaces the Euclidean goal cost with the unsquared metric; terminal state = last-1, see prereg)
#   qrl -> added, W=1, POW=2 (the Bursting / llqrl setting).  Results: results/<twin>/<TAG>_dc_<kind>/p<seed>. SMOKE=1: smoke head, 2 tasks, p42.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl} PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
source /scratch/js16012/tmp/bypass/t2g/units.sh
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) if [ -z "$RESUB" ]; then echo "bad node $(hostname -s): resubmitting once"; sbatch --export=ALL,RESUB=1 --job-name=${SLURM_JOB_NAME} "$0"; fi; exit 99;; esac
R=/scratch/js16012/H-JEPA_official; urow ${FULL:?} || exit 9; HP=$(hpath ${HEADDIR:-${KIND:?}})   # HEADDIR e.g. qrl_f25 (phase 2 coverage heads)
case $KIND in t2g) MODE_ONLY=1; PW=1;; qrl) MODE_ONLY=0; PW=2;; *) echo "unknown kind"; exit 9;; esac
export DISTCOST=$HP DISTCOST_KIND=$KIND DISTCOST_W=1 DISTCOST_POW=${POW:-$PW} DISTCOST_ONLY=${ONLY:-$MODE_ONLY} DISTCOST_LIB=$CODE/heads.py
[ -f $DISTCOST ] || { echo "no head $DISTCOST"; exit 4; }; grep -q "DISTCOST hook" $R/h_jepa/hierarchical_solver.py || { echo "solver not patched"; exit 6; }; [ -f $TWINOBJ ] || { echo "no twin $TWIN"; exit 5; }
want=$($P -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['enc_hash'])" $HP)
have=$(CUDA_VISIBLE_DEVICES= $P -c "import sys; sys.path.insert(0, '$CODE'); import build_cache as B, torch; print(B.enc_hash(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get_level(2)))" $TWINOBJ)
[ -n "$want" ] && [ "$want" = "$have" ] && echo "ENC OK head trained on this twin's level-2 encoder ($have)" || { echo "BLOCKED: head hash ${want:-?} vs twin ${have:-?}"; exit 4; }
X=""; PS=${PSEEDS:-42 43 44}; [ -n "${SMOKE:-}" ] && { X="eval.num_eval=2"; PS=${PSEEDS:-42}; }
sfx=""; [ -n "${POW:-}${ONLY:-}" ] && sfx="_p${DISTCOST_POW}o${DISTCOST_ONLY}"
hsfx=${HEADDIR:+${HEADDIR#$KIND}}; tag=${TAG:-$EVALCFG}_dc_${KIND}${hsfx}${sfx}${SMOKE:+_smoke}; cd $R/h_jepa; SECONDS=0; rc=0; pids=""
echo "t2g-study eval | $TWIN | $EVALCFG | tag $tag | kind $KIND only $DISTCOST_ONLY pow $DISTCOST_POW | overrides [${OVERRIDES:-}] | node $(hostname -s)"
for s in $PS; do o=$H/results/$TWIN/$tag/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
  ( for attempt in 1 2 3; do $P eval.py --config-name ${EVALCFG:?} policy=$TWINOBJ seed=$s output.dir=$o ${OVERRIDES:-} $X 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|distance cost|distance head|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[p$s] /" | cut -c1-300; r=${PIPESTATUS[0]}; [ $r -ne 134 ] && break; done; exit $r ) & pids="$pids $!"
done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/[gpu] /'; done ) & mon=$!
for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for s in $PS; do [ -f $H/results/$TWIN/$tag/p$s/metrics.yaml ] || rc=1; done
echo "RESULT $TWIN $tag: $(for s in $PS; do grep -h ^success_rate $H/results/$TWIN/$tag/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
