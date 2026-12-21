#!/bin/bash
# Nov 25: planning-time dose test of the anchoring hypothesis. The level-2 planner's action box is tightened (1 sigma) or loosened (4 sigma)
# around the training macro-actions (default = 2nd-98th percentile). Plain against predict-the-change, uniform lengths, held two.
H=/scratch/js16012/hjepa_home; R=/scratch/js16012/H-JEPA_official; n=0
for spec in "pusht|pusht_" "cube|cube_" "fourroom|fourroom_" "ant|"; do e=${spec%%|*}; p=${spec##*|}; for a in rand_uni fact_uni_resid; do for sfx in "" _ts43; do N=${p}l2o_$a$sfx; ck=$H/ckpts/$e/${N}_fd2/seed42/${N}_fd2_object.ckpt; [ -f $ck ] || { echo "no twin: $N"; continue; }
  for sg in 1.0 4.0; do for s in 42 43; do o=$H/results/diag/clip/${N}_fd2_s$sg/p$s; [ -f $o/metrics.yaml ] && continue; mkdir -p $o
    sbatch --parsable --job-name=clip_${N}_s${sg}_p$s --export=ALL,ENV=$e,POLICY=$ck,EVALCFG=${e}_l2_seg,OUTDIR=$o,SEED=$s,OVERRIDES="+solver.solvers.level2.action_clip_sigma=$sg" $R/scripts/slurm_nyu/hjepa_eval.sbatch > /dev/null && n=$((n+1)); done; done; done; done; done
echo "submitted $n clip evaluations"
