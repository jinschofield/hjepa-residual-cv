# Dec 11 (distance-baselines kit). Sourced by every job and script. Learned goal distances (CRL, QRL, HILP heads, "adapted to H-JEPA latents")
# on the frozen PLAIN H-JEPA (<env>_l2o_fixed2; AntMaze unprefixed). Training seeds: AntMaze 42 43 44, FourRoom 42 (user, Dec 11).
# Only the planner's goal score changes (DISTCOST hook). Reuses burst_lower's common.sh (S H R P L, stage, gl_pick); DIST_LOWER_COMMON
# overrides it (static checks on Torch only).
source ${DIST_LOWER_COMMON:-/scratch/js16012/burst_lower/jobs/common.sh} || return 1
KD=${KD:-$S/burst_dist}; JD=$KD/jobs; CODE=$KD/code
ACCOUNT=ds_ga_1008_002-2026fa; PARTITION=c12m85-a100-1
KINDS="crl qrl hilp"
tseeds_of() { case $1 in ant) echo "${ANT_SEEDS:-42 43 44}";; fourroom) echo "42";; esac; }
tsuf() { [ "${1:-42}" = 42 ] || echo "_ts$1"; }
# Training units "env:seed"; evaluation units "env:seed:kind:evi" (evi 1 = normal goals, 2 = far goals).
train_units() { for e in ${ENVS:-fourroom ant}; do for t in $(tseeds_of $e); do echo $e:$t; done; done; }
eval_units() { for e in ${ENVS:-fourroom ant}; do for t in $(tseeds_of $e); do for k in ${KINDS_RUN:-$KINDS}; do echo $e:$t:$k:$1; done; done; done; }
# Wall-time estimate (hours) of one evaluation unit = 3 planner seeds packed on one GPU (grid kit: Torch times x 1.3 margin, packing 1.6x,
# plus the head term). Used to pack units into jobs under the 12 h limit.
uest() { case $1:$2 in ant:1) echo 3.5;; fourroom:1) echo 2.5;; ant:2) echo 5;; fourroom:2) echo 3.5;; esac; }

# One row per environment and training seed. Sets ENVDIR FULL TWIN FULLOBJ TWINOBJ L1TR L1VA ZTR ZVA HD EVALS.
# EVALS entries "config|tag|task file|overrides" (overrides comma-separated): 1 = normal goals, 2 = far goals (the task sets and overrides
# of the far-goal baselines, burst_hier hier_common.sh hrow: FourRoom far_c3, AntMaze ant_l2_seg_d5).
drow() {
  E=$1; TS=${2:-42}; local T=assets/eval_trajs
  case $E in
    ant)      ENVDIR=ant;      FULL=l2o_fixed2$(tsuf $TS);          L1TR=$H/l3cache/l1_train.pt;          L1VA=$H/l3cache/l1_val.pt
              EVALS="ant_l2_seg|ant_l2_seg|$T/ant/expert_grid_d3_n50.pt| ant_l2_seg_d5|ant_l2_seg_d5|$T/ant/expert_grid_d5_n50.pt|";;
    fourroom) ENVDIR=fourroom; FULL=fourroom_l2o_fixed2$(tsuf $TS); L1TR=$H/l3cache/fourroom_l1_train.pt; L1VA=$H/l3cache/fourroom_l1_val.pt
              EVALS="fourroom_l2_seg|fourroom_l2_seg|$T/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt| fourroom_l2_seg|far_c3|$T/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt|load_eval_trajs_path=$T/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt,eval.goal_offset_steps=92,eval.eval_budget=322";;
    *) echo "unknown environment: $1"; return 1;;
  esac
  TWIN=${FULL}_fd2; FULLOBJ=$H/ckpts/$ENVDIR/$FULL/seed42/${FULL}_object.ckpt; TWINOBJ=$H/ckpts/$ENVDIR/$TWIN/seed42/${TWIN}_object.ckpt
  local sfx=${SMOKE:+_smoke}; ZTR=$H/l3cache/dist_${E}_s${TS}_l2z${sfx}_train.pt; ZVA=$H/l3cache/dist_${E}_s${TS}_l2z${sfx}_val.pt; HD=$H/distheads${sfx}/$E/s$TS
}
devalrow() { echo $EVALS | tr ' ' '\n' | sed -n "${1}p"; }
headpath() { echo $HD/$1/head.pt; }                                       # KIND -> checkpoint (after drow)
dtag() { echo "${1}_dc_${2}${SMOKE:+_smoke}"; }                           # eval tag, kind -> results/<twin>/<tag>_dc_<kind>/p<seed>
unit_done() {  # env:seed:kind:evi -> 0 if all three planner seeds have metrics
  local e t k i; IFS=: read -r e t k i <<< "$1"; drow $e $t; IFS='|' read -r _c TAG _f _o <<< "$(devalrow $i)"
  for s in 42 43 44; do [ -f $H/results/$TWIN/$(dtag $TAG $k)/p$s/metrics.yaml ] || return 1; done; }
patched() { grep -q "DISTCOST hook (baselines/distance, Dec 11)" $R/h_jepa/hierarchical_solver.py; }
# Torch md5 of every input file (H/... and R/...), so a different copy on Bursting is seen, not assumed.
md5check() {  # prints one line per file: OK / MISSING / DIFFERENT; returns 1 if any is not OK (optional filter: $1 = grep pattern)
  local bad=0
  while read -r want f; do [ -n "${1:-}" ] && ! echo "$f" | grep -q -- "$1" && continue
    case $f in H/*) p=$H/${f#H/};; R/*) p=$R/${f#R/};; esac
    if [ ! -f $p ]; then echo "MISSING   $p"; bad=1
    else have=$(md5sum < $p | cut -d' ' -f1); [ "$have" = "$want" ] && echo "OK        $p" || { echo "DIFFERENT $p (have $have, Torch $want)"; bad=1; }; fi
  done < $KD/MANIFEST_torch_md5.txt; return $bad
}
