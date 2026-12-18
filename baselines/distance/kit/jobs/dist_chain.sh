#!/bin/bash
# Dec 11 (distance kit). Submits only what is missing; safe to re-run. DRY=1 prints the sbatch lines and submits nothing.
#   PARTS="smoke"       the smoke job (the only job of a first real run)
#   PARTS="train eval"  after SMOKE PASS: ONE head-training job (every head of every training unit packed on one GPU: FourRoom s42,
#                       AntMaze s42 s43 s44 x crl qrl hilp = 12 processes), then the normal-goal evaluation units packed into jobs
#   PARTS="far"         the far-goal evaluation units (FourRoom far_c3, AntMaze ant_l2_seg_d5), packed the same way
# An evaluation unit = one head on one training seed = planner seeds 42 43 44 as 3 processes on one GPU. Units run one after another inside
# a job; first-fit-decreasing packing by estimated hours (uest) up to PACK_H (default 10) per job; --time = 1.2 x estimate + 0.5 h, max 12 h.
# Evaluation jobs whose heads are not trained yet wait (afterok) on the training job.
# ENVS (default "fourroom ant"), ANT_SEEDS (default "42 43 44"), KINDS_RUN, NOSMOKE=1 skips the smoke gate, MAXSUB (default 20) caps one run.
source ${DIST_COMMON:-/scratch/js16012/burst_dist/jobs/dist_common.sh} || exit 9
PARTS=${PARTS:-smoke}; KR=${KINDS_RUN:-$KINDS}; MAXSUB=${MAXSUB:-20}; PACK_H=${PACK_H:-10}; nsub=0; fake=900000; QD=$KD/queued_units; mkdir -p $QD
inq() { [ -n "${DRY:-}" ] && ! command -v squeue >/dev/null && return 1; squeue -h -j "$1" -o %i 2>/dev/null | grep -q .; }   # job id still in the queue
queued_name() { squeue -h -u $USER -n "$1" -o %i 2>/dev/null | head -1; }
submit() {  # name, time, exports, script, [dependency] -> sets SUBID (no subshell, so the count and the cap hold)
  local name=$1 t=$2 ex=$3 sc=$4 dep=${5:-}; [ $nsub -ge $MAXSUB ] && { echo "CAP $MAXSUB reached: not submitting $name" >&2; return 1; }
  local cmd="sbatch --parsable --job-name=$name --time=$t ${dep:+--dependency=afterok:$dep} --export=ALL,$ex $JD/$sc"
  nsub=$((nsub + 1))
  if [ -n "${DRY:-}" ]; then fake=$((fake + 1)); SUBID=$fake; echo "DRY: $cmd"; else SUBID=$($cmd) || return 1; echo "SUBMITTED $SUBID: $cmd"; fi
}
gate() { [ -f $KD/SMOKE_OK ] || [ -n "${NOSMOKE:-}" ] || { echo "smoke gate: $KD/SMOKE_OK missing (run PARTS=smoke and read its log first)"; return 1; }; }
patched || echo "NOTE: the DISTCOST hook is not in $R/h_jepa/hierarchical_solver.py yet; evaluation jobs would stop at once (PASTE block 3)"
TRID=""; TRMISS=""
for u in $(train_units); do IFS=: read -r e t <<< "$u"; drow $e $t; for k in $KR; do [ -f $(headpath $k) ] || { TRMISS="$TRMISS $u"; break; }; done; done
q=$(queued_name dtr_all); [ -n "$q" ] && TRID=$q
for part in $PARTS; do case $part in
  smoke)
    if [ -f $KD/SMOKE_OK ]; then echo "smoke: passed already ($(cat $KD/SMOKE_OK))"; elif [ -n "$(queued_name dsmoke)" ]; then echo "smoke: queued/running"
    else submit dsmoke 02:30:00 "KD=$KD" dist_smoke.sbatch; fi;;
  train)
    gate || exit 1
    if [ -z "$TRMISS" ]; then echo "train: all heads present"; elif [ -n "$TRID" ]; then echo "train: queued/running ($TRID)"
    else ul=$(echo $TRMISS | tr ' ' '+'); nu=$(echo $TRMISS | wc -w); th=$([ $nu -gt 1 ] && echo 10:00:00 || echo 05:00:00)
      submit dtr_all $th "UNITS=$ul,KINDS_RUN=$(echo $KR | tr ' ' '+')" dist_train.sbatch || exit 1; TRID=$SUBID; fi;;
  eval|far)
    gate || exit 1; evi=$([ $part = eval ] && echo 1 || echo 2); pend=""
    held=" "; for f in $QD/*.txt; do [ -f $f ] || continue; id=$(basename $f .txt); if inq $id; then held="$held$(tr '\n' ' ' < $f)"; else [ -n "${DRY:-}" ] || rm -f $f; fi; done
    for u in $(eval_units $evi); do
      if unit_done $u; then echo "$part $u: done"; continue; fi
      case "$held" in *" $u "*) echo "$part $u: queued/running"; continue;; esac
      IFS=: read -r e t k i <<< "$u"; drow $e $t
      if [ ! -f $(headpath $k) ] && [ -z "$TRID" ]; then echo "$part $u: head missing and no training job queued (add 'train' to PARTS)"; continue; fi
      pend="$pend $u"; done
    # first-fit decreasing by estimated hours
    sorted=$(for u in $pend; do IFS=: read -r e t k i <<< "$u"; echo "$(uest $e $i) $u"; done | sort -rn -k1,1)
    declare -a BIN_U=() BIN_H=()
    while read -r h u; do [ -n "$u" ] || continue; placed=0
      for j in "${!BIN_H[@]}"; do if awk -v a=${BIN_H[$j]} -v b=$h -v c=$PACK_H 'BEGIN{exit !(a+b<=c+1e-9)}'; then BIN_U[$j]="${BIN_U[$j]}+$u"; BIN_H[$j]=$(awk -v a=${BIN_H[$j]} -v b=$h 'BEGIN{print a+b}'); placed=1; break; fi; done
      [ $placed = 1 ] || { BIN_U+=("$u"); BIN_H+=("$h"); }; done <<< "$sorted"
    for j in "${!BIN_U[@]}"; do ul=${BIN_U[$j]}; need=""
      for u in $(echo $ul | tr '+' ' '); do IFS=: read -r e t k i <<< "$u"; drow $e $t; [ -f $(headpath $k) ] || need=1; done
      tl=$(awk -v h=${BIN_H[$j]} 'BEGIN{m=int((1.2*h+0.5)*60+0.5); if(m>720)m=720; printf "%02d:%02d:00", int(m/60), m%60}')
      echo "  job $((j + 1)): ${BIN_H[$j]} h estimated, limit $tl: $(echo $ul | tr '+' ' ')"
      submit dev${evi}_$((j + 1)) $tl "EUNITS=$ul" dist_eval.sbatch ${need:+$TRID} || exit 1
      [ -n "${DRY:-}" ] || echo $ul | tr '+' '\n' > $QD/$SUBID.txt; done
    unset BIN_U BIN_H;;
  *) echo "unknown part $part"; exit 1;;
esac; done
echo "submitted ${nsub} job(s)${DRY:+ (DRY: nothing was submitted)}"
