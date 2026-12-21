# Dec 9. Sourced by every job and script of the "rlb" runs: level 2 trained on top of the FROZEN single-level residual lower level
# (<env>_lewm_resid), with the four level-2 recipes of the l2o_* arms, at training seeds 42 43 44. Training seed TS of level 2 sits on
# lower-level seed TS (lower seed 42: Bursting's Dec 9 run for FourRoom, Cube, AntMaze; Torch's Dec 2 run for Push-T, copied over).
# Waves: 1 = lower seeds 43/44 + their flat-planner evaluations (hier_lower; residual in 4 envs, ordinary in FourRoom and Cube) and the
# far-goal baselines at seeds 43/44, all on the CV account; 2 = level-1 caches (hier_cache, 3 seeds per GPU) and the 48 top levels (hier_train,
# one arm x 3 seeds per GPU); 3 = evaluations (hier_eval, 3 planner seeds per GPU; FourRoom on Torch CPU). hier_chain.sh WAVE=1|2|3.
# Reuses burst_lower's common.sh (paths, envrow, modelname, gl_pick, model_report, stage). LOWER_COMMON overrides it (the Torch smoke test).
source ${LOWER_COMMON:-/scratch/js16012/burst_lower/jobs/common.sh} || return 1
KH=${KH:-$S/burst_hier}; JH=$KH/jobs

# The four level-2 recipes, copied from tmp/bypass/launch_newenv.sh (Dec 1) and tmp/reach/launch_l2_arm.sh (Nov 20-25), which made the l2o_* arms.
# Everything else is train_l3.py's default, as for those arms: 5 epochs x 71875 steps, batch 128, lr = level2.lr of the config, length loss 0.1.
# Training seeds as for the l2o_*_ts43/_ts44 arms: run folder seed42, TRAIN_SEED=<TS> in the environment, name suffix _ts<TS>.
F="--mode fixed --stride 2 --d_min 2 --d_max 2"; U="--mode random --d_min 1 --d_max 3 --hist 1:0.34;2:0.33;3:0.33"
ARMS="l2o_fixed2 l2o_fact_fixed2_resid l2o_rand_uni l2o_fact_uni_resid"
armspec() { case $1 in
  l2o_fixed2)            echo "$F";;                                                   # plain
  l2o_fact_fixed2_resid) echo "$F --factored_lambda 0 --factored_mode resid";;         # residual level 2
  l2o_rand_uni)          echo "$U";;                                                   # length loss (varied lengths 1-3 + length head, weight 0.1)
  l2o_fact_uni_resid)    echo "$U --factored_lambda 0 --factored_mode resid";;         # both
  *) echo "unknown arm $1" >&2; return 1;; esac; }
armkind() { case $1 in *_resid) echo resid;; *) echo plain;; esac; }       # what level 2 must be
tsuf() { [ "${1:-42}" = 42 ] || echo "_ts$1"; }
armname() { echo "${1}_rlb_${2}$(tsuf ${3:-42})"; }                         # e.g. fourroom_rlb_l2o_fixed2_ts43 (rlb = residual lower level)

# envrow of burst_lower plus Push-T (not in burst_lower; recipe of Torch's pusht_lewm_resid, Dec 2: config pusht_lewm, 10 epochs, batch 128).
envrow2() {
  E=$1                                                                       # every caller that loops over environments relies on this
  if [ $1 = pusht ]; then ENVDIR=pusht; CONFIG=pusht_lewm; FLATCFG=pusht_flat; TRAINH5=pusht_expert_train; VALH5=pusht_expert_val
    TRAINBYTES=46326087680; VALBYTES=16237932; TASKDIR=pusht; TASKFILE=goal_offset_75_val.pt; DEF_EPOCHS=10
  else envrow $1; fi
}

# One row per environment and lower-level seed TS (default 42). Sets E TS L2CFG LEWM LEWMD LEWMOBJ BASE BASED BASEOBJ CP EVALS.
# EVALS: space-separated entries "config|tag|task file|overrides" (overrides comma-separated). The l2o_* results to compare with are
# $H/results/<l2o arm>_fd2/<baseline tag>/p42..44 on Torch; baseline tags: FourRoom far = cpu_c3, Cube far = cpu_o40 (both run on CPU
# nodes there with the same overrides), others as here. Final scope (Dec 9): normal goals in all four, far goals in FourRoom and AntMaze only;
# FourRoom is evaluated here on GPU (default; far tag far_c3 = the cpu_c3 settings on GPU) or on Torch CPU (torch_fourroom/, tag cpu_c3).
# Far baselines on the plain lower level exist for ts42 only; wave 1 runs ts43/44 here (FourRoom far_c3, AntMaze ant_l2_seg_d5).
hrow() {
  envrow2 $1 || return 1; E=$1; TS=${2:-${TS:-42}}; L2CFG=${E}_hjepa_l2_seg; LEWM=$(modelname $E resid); LEWMD=$H/ckpts/$ENVDIR/$LEWM/seed$TS
  local ov=LEWMOBJ_OVERRIDE_$TS; LEWMOBJ=${!ov:-$LEWMD/${LEWM}_object.ckpt}          # per-seed override: the Torch smoke test only
  BASE=${E}_rlb_base_s$TS; BASED=$H/ckpts/$ENVDIR/$BASE/seed42; BASEOBJ=$BASED/${BASE}_object.ckpt; CP=$H/l3cache/${E}_rlb_s${TS}_l1
  local T=assets/eval_trajs
  case $E in
    fourroom) EVALS="fourroom_l2_seg|fourroom_l2_seg|$T/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt|
fourroom_l2_seg|far_c3|$T/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt|load_eval_trajs_path=$T/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt,eval.goal_offset_steps=92,eval.eval_budget=322";;
    ant)      EVALS="ant_l2_seg|ant_l2_seg|$T/ant/expert_grid_d3_n50.pt|
ant_l2_seg_d5|ant_l2_seg_d5|$T/ant/expert_grid_d5_n50.pt|";;
    pusht)    EVALS="pusht_l2_seg|pusht_l2_seg|$T/pusht/goal_offset_75_val.pt|";;          # far (o100) dropped from the final scope
    cube)     EVALS="cube_l2_seg|cube_l2_seg|$T/ogbench/goal_offset_20_pickup_val.pt|";;     # far (o40) dropped from the final scope
    scene)    EVALS="scene_l2_seg|scene_l2_seg|$T/scene/goal_offset_20_val.pt|";;
    reacher)  EVALS="reacher_l2_seg|reacher_l2_seg|$T/reacher/goal_offset_25_val.pt|";;
  esac
  EVALS=$(echo "$EVALS" | tr '\n' ' ')
}
# Push-T path: "full" if the 46 GB training file is here (lower seeds 43 44 trained here), else "fallback": lower seed 42 only, the level-1
# cache shipped from Torch (pusht_rl_l1_*, built Dec 5 from the same seed-42 object), Push-T at training seed 42 only.
pathmode() { [ "$1" = pusht ] || { echo full; return; }; [ -f $H/pusht_expert_train.h5 ] && [ "$(stat -L -c %s $H/pusht_expert_train.h5)" -eq 46326087680 ] && echo full || echo fallback; }
tseeds() { [ "$(pathmode $1)" = full ] && echo "42 43 44" || echo "42"; }
# The existing l2o arms on the plain (authors') level 1, for the far-goal baselines at training seeds 43 44.
basename_() { echo "$([ $1 = ant ] || echo ${1}_)${2}$(tsuf ${3:-42})"; }
evalrow() { echo $EVALS | tr ' ' '\n' | sed -n "${1}p"; }                 # the k-th EVALS entry (k = 1, 2, ...)
nevals() { echo $EVALS | wc -w; }

# The exact command lines (one place, so the Torch smoke test and the Bursting jobs build the same commands).
# Level 2 (run with TRAIN_SEED=$TS in the environment):
l2args() { echo "--name $(armname $E $1 $TS) --seed 42 --level 2 --config $L2CFG --pretrained $BASEOBJ --cache ${CP}_train.pt --val_cache ${CP}_val.pt --out_root $H/ckpts/$ENVDIR $(armspec $1) --log_every 2000"; }
# Lower level at seed TS, VAR = resid (the residual lower level) or ord (the ordinary single level, mode full): the recipe of the SAME model
# at seed 42, read from ITS saved config.yaml (epochs, batch; residual switch present for resid, absent for ord), so seeds differ only in the seed.
lowervars() { LN=$(modelname $E ${VAR:-resid}); LD=$H/ckpts/$ENVDIR/$LN/seed$TS; LOBJ=$LD/${LN}_object.ckpt; LRES=$H/results/${LN}$( [ $TS = 42 ] || echo _s$TS )/$FLATCFG; }
lower_recipe() {   # sets LEP LBS from seed 42's config.yaml of model LN; returns 1 if it is missing or of the wrong kind
  local c=$H/ckpts/$ENVDIR/$LN/seed42/config.yaml; [ -f $c ] || { echo "no $c"; return 1; }
  if [ "${VAR:-resid}" = resid ]; then grep -A2 "^  factored:" $c | grep -q "mode: resid" || { echo "seed 42 config is not residual: $c"; return 1; }
  else ! grep -q "^  factored:" $c || { echo "seed 42 config of the ordinary model has a factored block: $c"; return 1; }; fi
  LEP=$(grep -m1 "^  max_epochs:" $c | awk '{print $2}'); LBS=$(awk '/^loader:/{f=1} f&&/batch_size:/{print $2; exit}' $c)
  LEP=${LEP_OVERRIDE:-$LEP}; LBS=${LBS_OVERRIDE:-$LBS}; [ -n "$LEP" ] && [ -n "$LBS" ]                     # overrides: the Torch smoke test only
}
lower_args() { echo "--config-name $CONFIG output_model_name=$LN trainer.max_epochs=$LEP loader.batch_size=$LBS $(extra_for ${VAR:-resid}) seed=$TS planning_eval.enabled=false final_probing_decoding_eval.enabled=false"; }

# The level-1 base that train_l3.py copies: a link to the lower level's object plus its normalizer.pt (train_l3 copies the normalizer from
# the folder of --pretrained). If the lower level's folder has no normalizer.pt, the one of <env>_hjepa_l2 is used: same dataset, and
# byte-identical to the lower level's own for Push-T, Scene, Cube and AntMaze, and for FourRoom the same statistics (only the dataset_name
# string differs) (checked on Torch, Dec 9). Last resort: the bundle's copies.
stage_base() {
  mkdir -p $BASED || return 1; ln -sfn $LEWMOBJ $BASEOBJ
  if [ ! -f $BASED/normalizer.pt ]; then
    if [ -f $(dirname $LEWMOBJ)/normalizer.pt ]; then cp $(dirname $LEWMOBJ)/normalizer.pt $BASED/ && echo "normalizer: from $(dirname $LEWMOBJ)"
    elif [ -f $H/ckpts/$ENVDIR/${E}_hjepa_l2/seed42/normalizer.pt ]; then cp $H/ckpts/$ENVDIR/${E}_hjepa_l2/seed42/normalizer.pt $BASED/ && echo "normalizer: from ${E}_hjepa_l2 (the lower level's folder has none)"
    elif [ -f $KH/normalizers/${E}_hjepa_l2_normalizer.pt ]; then cp $KH/normalizers/${E}_hjepa_l2_normalizer.pt $BASED/normalizer.pt && echo "normalizer: Torch's ${E}_hjepa_l2 copy from the bundle"
    else echo "no normalizer.pt for the base"; return 1; fi
  fi
  echo "$LEWMOBJ" > $BASED/SOURCE.txt
}
