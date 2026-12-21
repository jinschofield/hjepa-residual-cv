#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Packed sweep (Nov 25): several variants of one arm as parallel processes on ONE GPU.  ENVDIR, COMMON (shared train_l3 arguments),
# SPECS = "name1|extra args1@@name2|extra args2@@...".  Skips finished variants; train_l3 resumes from resume.pt after a requeue.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0; pids=""; names=""
# Guard (Nov 27): 40 training steps of the first variant before the packed run, so that an error in a new loss term stops the job in a minute.
G=$(echo "${SPECS:?}" | sed "s/@@.*//"); rm -rf /scratch/js16012/tmp/bypass/guard_$SLURM_JOB_ID
/scratch/js16012/envs/hjepa/bin/python train_l3.py --name guard --seed 42 ${COMMON:?} ${G#*|} --epochs 1 --steps_per_epoch 40 --out_root /scratch/js16012/tmp/bypass/guard_$SLURM_JOB_ID 2>&1 | grep -v -i "warn\|deprecat" | tail -4
[ ${PIPESTATUS[0]} -eq 0 ] || { echo "GUARD FAILED"; exit 7; }; rm -rf /scratch/js16012/tmp/bypass/guard_$SLURM_JOB_ID; echo "guard passed"
while IFS= read -r spec; do [ -z "$spec" ] && continue; name=${spec%%|*}; extra=${spec#*|}; names="$names $name"
  [ -f $HJEPA_HOME/ckpts/${ENVDIR:?}/$name/seed42/DONE ] && { echo "already finished: $name"; continue; }
  ( /scratch/js16012/envs/hjepa/bin/python train_l3.py --name $name --seed 42 ${COMMON:?} $extra 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | sed -u "s/^/[$name] /" ) & pids="$pids $!"
done <<< "$(echo "${SPECS:?}" | sed 's/@@/\n/g')"
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for name in $names; do [ -f $HJEPA_HOME/ckpts/$ENVDIR/$name/seed42/DONE ] || rc=1; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
