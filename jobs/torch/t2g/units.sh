# Dec 13 T2G study: unit table. urow NAME -> ENVDIR FULL TWIN L1TR L1VA FULLOBJ TWINOBJ ZTR ZVA TCLIP; hpath KIND -> head checkpoint.
# Code: /scratch/js16012/baselines/distance_t2g (copy of the Dec 13 snapshot + T2G head). Outputs: l3cache/t2g_<model>_l2z_*.pt, distheads_t2g/<model>/<kind>/head.pt
H=/scratch/js16012/hjepa_home; P=/scratch/js16012/envs/hjepa/bin/python; CODE=/scratch/js16012/baselines/distance_t2g
PLAIN="l2o_fixed2 fourroom_l2o_fixed2 pusht_l2o_fixed2 cube_l2o_fixed2"
BOTH="l2o_fact_uni_resid fourroom_l2o_fact_uni_resid pusht_l2o_fact_uni_resid cube_l2o_fact_uni_resid"
UNITS_ALL="$PLAIN $BOTH"
urow() {
  FULL=$1
  case $FULL in
    l2o_*) ENVDIR=ant; L1TR=$H/l3cache/l1_train.pt; L1VA=$H/l3cache/l1_val.pt; TCLIP=24;;
    fourroom_*) ENVDIR=fourroom; L1TR=$H/l3cache/fourroom_l1_train.pt; L1VA=$H/l3cache/fourroom_l1_val.pt; TCLIP=24;;
    pusht_*) ENVDIR=pusht; L1TR=$H/l3cache/pusht_l1_train.pt; L1VA=$H/l3cache/pusht_l1_val.pt; TCLIP=16;;
    cube_*) ENVDIR=cube; L1TR=$H/l3cache/cube_l1_train.pt; L1VA=$H/l3cache/cube_l1_val.pt; TCLIP=16;;
    *) echo "unknown unit $FULL"; return 1;;
  esac
  TWIN=${FULL}_fd2; FULLOBJ=$H/ckpts/$ENVDIR/$FULL/seed42/${FULL}_object.ckpt; TWINOBJ=$H/ckpts/$ENVDIR/$TWIN/seed42/${TWIN}_object.ckpt
  local s=${SMOKE:+_smoke}; ZTR=$H/l3cache/t2g_${FULL}_l2z${s}_train.pt; ZVA=$H/l3cache/t2g_${FULL}_l2z${s}_val.pt
}
hpath() { echo $H/distheads_t2g${SMOKE:+_smoke}/$FULL/$1/head.pt; }   # after urow
