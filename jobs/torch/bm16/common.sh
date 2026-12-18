# Dec 16 baseline-matrix fill (tiers 1-3). Sourced by every bm16 job. Thin launchers around the existing machinery; no method code here.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; P=/scratch/js16012/envs/hjepa/bin/python; B=/scratch/js16012/tmp/bypass; D=$B/bm16
SNAP=/scratch/js16012/baselines/distance_snap_dec13/burst_dist/code   # CRL / QRL / HILP (the code of the existing CRL/HILP/QRL rows)
POD=/scratch/js16012/baselines/distance                              # podreg (the code of the existing podreg row)
T2G=/scratch/js16012/baselines/distance_t2g                          # T2G, and QRL on the "both" model (the code of the existing rows)
FAR="load_eval_trajs_path=assets/eval_trajs/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt eval.goal_offset_steps=92 eval.eval_budget=322"
gpu_env() { export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl; export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}; }
# bad nodes (list of the existing launchers): go back to the queue instead of self-resubmitting under another account
badnode() { case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132)
  echo "bad node $(hostname -s), restart count ${SLURM_RESTART_COUNT:-0}"; if [ ${SLURM_RESTART_COUNT:-0} -lt 4 ]; then scontrol requeue $SLURM_JOB_ID; sleep 120; fi; exit 99;; esac; }
export RESUB=1   # the existing launchers then never resubmit themselves
# head path and settings of one learned-distance cell: dcell MODEL KIND -> HEAD LIB POW ONLY (ONLY empty = variable not set, as in the launcher of that row)
dcell() { local m=$1 k=$2
  case $m:$k in
    l2o_fixed2:qrl) HEAD=/scratch/js16012/burst_results/distheads/ant/s42/qrl/head.pt; LIB=$SNAP/heads.py; POW=2; ONLY="";;     # the head of the existing AntMaze plain + QRL cells (normal, 5, 6, 7 cells)
    l2o_fixed2:crl|l2o_fixed2:hilp) HEAD=${HR:-$H}/distheads/ant/s42/$k/head.pt; LIB=$SNAP/heads.py; POW=2; ONLY="";;                  # Dec 17: retrained on Torch (the Bursting heads were not copied)
    l2o_fixed2:podreg) HEAD=$H/distheads/ant/s42/podreg/head.pt; LIB=$POD/heads.py; POW=2; ONLY="";;
    fourroom_l2o_fixed2:qrl) HEAD=/scratch/js16012/burst_results/distheads/fourroom/s42/qrl/head.pt; LIB=$SNAP/heads.py; POW=2; ONLY="";;   # Dec 17: the Bursting head of the FourRoom plain + QRL rows
    fourroom_l2o_fixed2:podreg) HEAD=${HR:-$H}/distheads/fourroom/s42/podreg/head.pt; LIB=$POD/heads.py; POW=2; ONLY="";;
    *:t2g) HEAD=${HR:-$H}/distheads_t2g/$m/t2g/head.pt; LIB=$T2G/heads.py; POW=1; ONLY=1;;
    l2o_fact_fixed2_resid:qrl) HEAD=$H/distheads_t2g/$m/qrl_f100/head.pt; LIB=$T2G/heads.py; POW=2; ONLY=0;;   # Dec 17: the full-data head of the Dec 13 coverage study
    *fact_fixed2_resid:qrl) HEAD=${HR:-$H}/distheads_t2g/$m/qrl/head.pt; LIB=$T2G/heads.py; POW=2; ONLY=0;;        # Dec 17 residual-only heads (recipe of the both-model QRL heads)
    *fact_uni_resid:qrl) HEAD=${HR:-$H}/distheads_t2g/$m/qrl/head.pt; LIB=$T2G/heads.py; POW=2; ONLY=0;;
    *:podreg) HEAD=${HR:-$H}/distheads_llqrl/$m/podreg/head.pt; LIB=$POD/heads.py; POW=2; ONLY="";;
    *:crl|*:hilp|*:qrl) HEAD=${HR:-$H}/distheads_llqrl/$m/$k/head.pt; LIB=$SNAP/heads.py; POW=2; ONLY="";;
    *) echo "unknown cell $m $k"; return 1;;
  esac; }
envof() { case $1 in fourroom_*) echo fourroom;; pusht_*) echo pusht;; cube_*) echo cube;; scene_*) echo scene;; l2o_*) echo ant;; esac; }
# enc-hash check of the t2g/llqrl launchers: the head was trained on this twin's level-2 encoder
enccheck() { local hp=$1 tw=$2 want have
  want=$(CUDA_VISIBLE_DEVICES= $P -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['enc_hash'])" $hp 2>/dev/null | tail -1)
  have=$(CUDA_VISIBLE_DEVICES= $P -c "import sys; sys.path.insert(0, '$SNAP'); import build_cache as B, torch; print(B.enc_hash(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get_level(2)))" $tw 2>/dev/null | tail -1)
  [ -n "$want" ] && [ "$want" = "$have" ] && echo "ENC OK $(basename $(dirname $(dirname $hp)))/$(basename $(dirname $hp)) on $(basename $tw) ($have)" || { echo "BLOCKED: head hash ${want:-?} vs twin ${have:-?} ($hp)"; return 4; }; }
# one evaluation: evalrun MODEL KIND(or -) EVALCFG TAGBASE "OVERRIDES" "PSEEDS"  -> results/<MODEL>_fd2/<TAGBASE>[_dc_<KIND>]/p<seed>; seeds as parallel processes
evalrun() { local m=$1 k=$2 cfg=$3 tb=$4 ov=$5 ps=$6 e tw tag pids="" rc=0 s o
  e=$(envof $m); tw=$H/ckpts/$e/${m}_fd2/seed42/${m}_fd2_object.ckpt; [ -f $tw ] || { echo "no twin $tw"; return 5; }
  unset DISTCOST DISTCOST_KIND DISTCOST_W DISTCOST_POW DISTCOST_ONLY DISTCOST_LIB; tag=$tb
  if [ "$k" != - ]; then dcell $m $k || return 9; [ -f $HEAD ] || { echo "no head $HEAD"; return 4; }; enccheck $HEAD $tw || return 4
    [ -n "${DC_ONLY:-}" ] && ONLY=$DC_ONLY; [ -n "${DC_POW:-}" ] && POW=$DC_POW   # Dec 17 opt-in overrides (replace-mode follow-up); unset = the row's own settings
    export DISTCOST=$HEAD DISTCOST_KIND=$k DISTCOST_W=1 DISTCOST_POW=$POW DISTCOST_LIB=$LIB; [ -n "$ONLY" ] && export DISTCOST_ONLY=$ONLY; tag=${tb}_dc_$k${DC_SUF:-}; fi
  echo "EVAL $m $cfg -> ${m}_fd2/$tag | kind $k w ${DISTCOST_W:-} pow ${DISTCOST_POW:-} only ${DISTCOST_ONLY:-unset} lib ${DISTCOST_LIB:-} | overrides [$ov] | seeds [$ps] | node $(hostname -s)"
  cd $R/h_jepa
  for s in $ps; do o=$H/results/${m}_fd2/$tag/p$s; [ -f $o/metrics.yaml ] && { echo "done: p$s"; continue; }; mkdir -p $o
    ( for attempt in 1 2 3; do $P eval.py --config-name $cfg policy=$tw seed=$s output.dir=$o $ov 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|distance cost|distance head|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$tag p$s] /" | cut -c1-300; r=${PIPESTATUS[0]}; [ $r -ne 134 ] && break; done; exit $r ) & pids="$pids $!"
  done
  for p in $pids; do wait $p || rc=1; done
  for s in $ps; do [ -f $H/results/${m}_fd2/$tag/p$s/metrics.yaml ] || rc=1; done
  echo "RESULT ${m}_fd2 $tag: $(for s in $ps; do grep -h ^success_rate $H/results/${m}_fd2/$tag/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done) rc=$rc"; return $rc; }
