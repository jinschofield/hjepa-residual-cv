#!/bin/bash
# Dec 13 T2G study submission. $1 = smoke job id (afterok). Writes jobs.txt.
D=/scratch/js16012/tmp/bypass/t2g; source $D/units.sh; cd $D; S=$1
FAR="load_eval_trajs_path=assets/eval_trajs/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt eval.goal_offset_steps=92 eval.eval_budget=322"
JT=$(sbatch --parsable --time=04:00:00 --job-name=t2g_train_t2g --dependency=afterok:$S --export=ALL,KINDS=t2g,UNITS= train.sbatch)
JQ=$(KINDS=qrl UNITS="$BOTH" sbatch --parsable --job-name=t2g_train_qrl --dependency=afterok:$JT --export=ALL train.sbatch)
echo "train t2g $JT | train qrl $JQ" | tee jobs.txt
ev() { # name dep FULL KIND EVALCFG [TAG] [OVERRIDES]
  j=$(FULL=$3 KIND=$4 EVALCFG=$5 TAG=${6:-$5} OVERRIDES="${7:-}" sbatch --parsable --job-name=t2g_e_$1 --dependency=afterok:$2 --export=ALL eval.sbatch); echo "$1 $j" | tee -a jobs.txt; }
ev plain_t2g_ant   $JT l2o_fixed2 t2g ant_l2_seg
ev plain_t2g_fr    $JT fourroom_l2o_fixed2 t2g fourroom_l2_seg
ev plain_t2g_pusht $JT pusht_l2o_fixed2 t2g pusht_l2_seg
ev plain_t2g_cube  $JT cube_l2o_fixed2 t2g cube_l2_seg
ev both_qrl_ant    $JQ l2o_fact_uni_resid qrl ant_l2_seg
ev both_qrl_antd5  $JQ l2o_fact_uni_resid qrl ant_l2_seg_d5
ev both_qrl_antc6  $JQ l2o_fact_uni_resid qrl ant_l2_seg_c6
ev both_qrl_fr     $JQ fourroom_l2o_fact_uni_resid qrl fourroom_l2_seg
ev both_qrl_frfar  $JQ fourroom_l2o_fact_uni_resid qrl fourroom_l2_seg far_c3 "$FAR"
ev both_qrl_pusht  $JQ pusht_l2o_fact_uni_resid qrl pusht_l2_seg
ev both_qrl_cube   $JQ cube_l2o_fact_uni_resid qrl cube_l2_seg
ev both_t2g_ant    $JT l2o_fact_uni_resid t2g ant_l2_seg
ev both_t2g_fr     $JT fourroom_l2o_fact_uni_resid t2g fourroom_l2_seg
ev both_t2g_pusht  $JT pusht_l2o_fact_uni_resid t2g pusht_l2_seg
ev both_t2g_cube   $JT cube_l2o_fact_uni_resid t2g cube_l2_seg
