#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: the per-call planning log WITH the skill prior on (planner seed 42), to compare the failure signals with the existing no-prior log of the same model.
# ENV, EVALCFG, FULL (base model), W (prior weight), TOL.  Output tag: <twin>_sp<W>.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
H=$HJEPA_HOME; D=$H/results/diag/ambition_l2; cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0; pids=""
for W in ${WEIGHTS:?}; do T=${FULL:?}_fd2; N=${T}_sp$W; o=$D/${N}_p42_eval; [ -f $o/metrics.yaml ] && { echo "done $N"; continue; }; rm -rf $o $D/${N}_p42.jsonl; mkdir -p $o
  ( SKILLPRIOR=$H/ckpts/${ENV:?}/$FULL/seed42/skill_prior.pt SKILLPRIOR_W=$W SKILLPRIOR_TOL=${TOL:-3} HJEPA_DIAG=$D/${N}_p42.jsonl /scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:?} policy=$H/ckpts/$ENV/$T/seed42/${T}_object.ckpt seed=42 output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "^\{|success_rate': |rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | tail -3 | sed -u "s/^/[$N] /" | cut -c1-200 ) & pids="$pids $!"
done
rc=0; for p in $pids; do wait $p || rc=1; done; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
