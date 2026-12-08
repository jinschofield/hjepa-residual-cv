#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/js16012/burst_kit/lower_bundle/torch_smoke/%x_%j.out
# Dec 8, Torch only: composes each environment's lower-level config exactly as the Bursting job does (same train_args), builds the model and
# the data, and takes 2 optimiser steps on the CPU with a batch of 8. VAR = ord | resid. Differences from the real job, all forced by the CPU:
# accelerator cpu, precision 32, 2 steps, batch 8, 2 workers, no validation, no resume file. Its outputs are deleted at the end.
source /scratch/js16012/burst_kit/lower_bundle/burst_lower/jobs/common.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MUJOCO_GL=osmesa; cd $R/h_jepa; VAR=${VAR:?}; EXTRA=$(extra_for $VAR); EPOCHS=1; BATCH=8; SECONDS=0
for e in ${ENVS:-scene fourroom reacher cube ant}; do envrow $e; NAME=zz_smoke_lower_${e}_$VAR; D=$H/ckpts/$ENVDIR/$NAME/seed42; t0=$SECONDS
  echo "CMD main_hjepa.py $(train_args)"
  timeout 420 $P main_hjepa.py $(train_args) trainer.accelerator=cpu trainer.precision=32 +trainer.max_steps=2 +trainer.limit_val_batches=0 trainer.num_sanity_val_steps=0 num_workers=2 loader.prefetch_factor=2 resume_every_n_steps=0 > $TMPDIR/$NAME.log 2>&1; rc=$?
  cf=$(grep -A3 -n "factored" $D/config.yaml 2>/dev/null | tr '\n' ' ' | cut -c1-120)
  echo "SMOKE $e $VAR rc=$rc seconds=$((SECONDS-t0)) | loss lines: $(tr '\r' '\n' < $TMPDIR/$NAME.log | grep -c -iE "step [0-9]+/|loss") | saved config: ${cf:-no factored key} | object: $(ls $D/*_object.ckpt 2>/dev/null | wc -l)"
  [ $rc -ne 0 ] && { echo "--- tail of the log"; tr '\r' '\n' < $TMPDIR/$NAME.log | grep -v -i "warn\|deprecat" | tail -12 | cut -c1-300; }
  f=$(ls $D/*_object.ckpt 2>/dev/null | head -1); [ -n "$f" ] && model_report $f
  case $D in */zz_smoke_lower_*/seed42) rm -rf $H/ckpts/$ENVDIR/$NAME;; esac; rm -f $TMPDIR/$NAME.log
done; echo "total seconds $SECONDS"
