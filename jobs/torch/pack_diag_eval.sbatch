#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 29: evaluations with the per-call top-level planning log (HJEPA_DIAG), three models per GPU, planner seed 42.  ENV, EVALCFG, FULLS (twin names, with _fd2).
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): resubmitting"; sbatch --job-name=${SLURM_JOB_NAME} "$0" >/dev/null 2>&1; exit 99;; esac
H=$HJEPA_HOME; D=$H/results/diag/ambition_l2; cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0; pids=""
for N in ${FULLS:?}; do o=$D/${N}_p42_eval; [ -f $o/metrics.yaml ] && { echo "done $N"; continue; }; mkdir -p $o
  [ -d $o/chunks ] || rm -f $D/${N}_p42.jsonl
  ( HJEPA_DIAG=$D/${N}_p42.jsonl /scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:?} policy=$H/ckpts/${ENV:?}/$N/seed42/${N}_object.ckpt seed=42 output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$N] /" | cut -c1-300 ) & pids="$pids $!"
done
rc=0; for p in $pids; do wait $p || rc=1; done; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
