#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 29: one logged evaluation per environment that also saves the encoded observation and goal of every planning call (HJEPA_DUMP). Four environments on one GPU.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh109|gh111|gh112|gh114|gh118|gh119|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): resubmitting"; sbatch --job-name=${SLURM_JOB_NAME} "$0" >/dev/null 2>&1; exit 99;; esac
H=$HJEPA_HOME; D=$H/results/diag/evaldump; mkdir -p $D; cd /scratch/js16012/H-JEPA_official/h_jepa; pids=""
for spec in ant:l2o_fixed2_fd2 fourroom:fourroom_l2o_fixed2_fd2 pusht:pusht_l2o_fixed2_fd2 cube:cube_l2o_fixed2_fd2; do e=${spec%:*}; N=${spec#*:}; o=$D/${e}_eval; rm -rf $o; mkdir -p $o
  ( HJEPA_DUMP=$D/${e}.pt HJEPA_DIAG=$D/${e}.jsonl /scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${e}_l2_seg policy=$H/ckpts/$e/$N/seed42/${N}_object.ckpt seed=42 output.dir=$o 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|rror|Traceback|[Aa]bort|Killed|CUDA|EGL" | sed -u "s/^/[$e] /" | cut -c1-300 ) & pids="$pids $!"
done
rc=0; for p in $pids; do wait $p || rc=1; done; echo "rc=$rc"; ls -la $D/*.pt; exit $rc
