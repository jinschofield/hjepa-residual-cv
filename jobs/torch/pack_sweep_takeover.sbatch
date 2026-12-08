#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 2: take over top-level trainings that crawl on shared CPU nodes.  For every variant that is not finished: stop its CPU jobs and the evaluations
# that waited on them, resume it here from its checkpoint (three processes on ONE GPU), and submit its evaluations when it is done.
# ENVDIR, COMMON, SPECS = "name|args@@name|args", EVALS = "cfg1 cfg2 ..." (evaluation configs to run for each finished variant).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4; B=/scratch/js16012/tmp/bypass
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0; pids=""; names=""; H=$HJEPA_HOME
while IFS= read -r spec; do [ -z "$spec" ] && continue; name=${spec%%|*}; extra=${spec#*|}
  [ -f $H/ckpts/${ENVDIR:?}/$name/seed42/DONE ] && { echo "already finished on CPU: $name (its evaluations are left as they are)"; continue; }
  names="$names $name"; scancel -u $USER -n ct_$name 2>/dev/null; for c in ${EVALS:?}; do scancel -u $USER -n pm_${name}${c#${ENVDIR}_l2_seg} 2>/dev/null; done; echo "took over $name"
done <<< "$(echo "${SPECS:?}" | sed 's/@@/\n/g')"
sleep 30
while IFS= read -r spec; do [ -z "$spec" ] && continue; name=${spec%%|*}; extra=${spec#*|}; case " $names " in *" $name "*) ;; *) continue;; esac
  ( /scratch/js16012/envs/hjepa/bin/python train_l3.py --name $name --seed 42 ${COMMON:?} $extra 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | sed -u "s/^/[$name] /" ) & pids="$pids $!"
done <<< "$(echo "${SPECS:?}" | sed 's/@@/\n/g')"
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for name in $names; do
  if [ -f $H/ckpts/$ENVDIR/$name/seed42/DONE ]; then for c in $EVALS; do [ -f $H/results/${name}_fd2/$c/p44/metrics.yaml ] || echo "eval $name $c: $(sbatch --parsable --job-name=pm_${name}${c#${ENVDIR}_l2_seg} --export=ALL,ENV=$ENVDIR,FULL=$name,HELD=2,EVALCFG=$c $B/pack_eval.sbatch)"; done; else rc=1; fi; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
