#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,h200_cds,l40s_public,h200_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:55:00
#SBATCH --requeue
#SBATCH --job-name=bm16_rh
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
# Dec 17 residual-only model with heads (pre-registered in resid_heads_prediction_dec17.md). One planner seed at a time, chunk resume,
# inner limit 110 minutes, one status refresh at the end. Unit line of rh_units.txt: MODEL KIND EVALCFG TAGBASE FAR(0/1) PLANNER_SEED TAG_SUFFIX.
D=/scratch/js16012/tmp/bypass/bm16; source $D/common.sh; badnode; gpu_env; SECONDS=0; LK=$D/locks_rh; mkdir -p $LK; END=6600
udir() { UO=$H/results/${1}_fd2/$4$([ $2 = - ] || echo _dc_$2)$([ $7 = - ] || echo $7)/p$6; }
live() { local j; j=$(cat $1/job 2>/dev/null); [ -n "$j" ] && [ "$j" != "$SLURM_JOB_ID" ] && squeue -h -j $j -t R,CF,CG -o %i 2>/dev/null | grep -q .; }
echo "rh worker $SLURM_JOB_ID on $(hostname -s) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) restart ${SLURM_RESTART_COUNT:-0}"; n=0
while [ $SECONDS -lt $END ]; do got=""
  while read -r m k cf tb fa s sf; do [ -n "$m" ] || continue; udir $m $k $cf $tb $fa $s $sf; [ -f $UO/metrics.yaml ] && continue
    if [ $k != - ]; then dcell $m $k; [ -f $HEAD ] || continue; fi   # a head that is not trained yet: skip the unit for now
    l=$LK/$m.$k.$tb.$s.$sf; if ! mkdir $l 2>/dev/null; then live $l && continue; fi
    echo $SLURM_JOB_ID > $l/job; sleep 2; [ "$(cat $l/job)" = "$SLURM_JOB_ID" ] || continue; got="$m $k $cf $tb $fa $s $sf"; break
  done < ${UNITS:-$D/rh_units.txt}
  [ -n "$got" ] || { echo "nothing left for this worker (elapsed ${SECONDS}s, $n units)"; break; }
  read -r m k cf tb fa s sf <<< "$got"; udir $m $k $cf $tb $fa $s $sf; c0=$(ls $UO/chunks 2>/dev/null | wc -l); t0=$SECONDS
  unset DC_ONLY DC_POW DC_SUF; [ $sf != - ] && export DC_SUF=$sf
  ( evalrun $m $k $cf $tb "$([ $fa = 1 ] && echo $FAR)" $s ) & ep=$!
  while kill -0 $ep 2>/dev/null; do sleep 20; [ $SECONDS -ge $END ] && { echo "inner limit: stopping the unit"; pkill -TERM -P $ep; kill $ep 2>/dev/null; pkill -u $USER -f "output.dir=$UO" ; break; }; done; wait $ep; r=$?
  echo "UNIT $got: rc=$r tasks $c0 -> $(ls $UO/chunks 2>/dev/null | wc -l) in $((SECONDS - t0))s"; rm -rf $LK/$m.$k.$tb.$s.$sf; n=$((n + 1))
  [ $r -ne 0 ] && [ ! -f $UO/metrics.yaml ] && [ $SECONDS -lt $END ] && { echo "unit failed; stop this worker"; FAILED=1; break; }
done; python3 $D/status.py 2>/dev/null
# feeder: one successor per worker while units remain (keeps the lane count constant without a login-node loop). Stops after a failed unit or 12 generations.
left=0; while read -r m k cf tb fa s sf; do [ -n "$m" ] || continue; udir $m $k $cf $tb $fa $s $sf; [ -f $UO/metrics.yaml ] || left=$((left + 1)); done < ${UNITS:-$D/rh_units.txt}
G=${GEN:-1}; echo "units left $left, generation $G"
if [ $left -gt 0 ] && [ -z "${FAILED:-}" ] && [ $G -lt 12 ] && [ ! -f $D/STOP_rh ]; then nj=$(sbatch --parsable --job-name=$SLURM_JOB_NAME ${LANE_ACCT:+--account=$LANE_ACCT} ${LANE_PART:+--partition=$LANE_PART} --export=ALL,GEN=$((G + 1)) $D/rh_worker.sbatch) && echo "$SLURM_JOB_NAME $nj successor of $SLURM_JOB_ID gen $((G + 1))" | tee -a $D/jobs.txt; fi
exit 0
