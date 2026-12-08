#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public   # H200 nodes cause the rc-134 abort (requeue watcher handles it); dropping them pushed the test-only start estimate from 2 h to 2 days
#SBATCH --gres=gpu:1
#SBATCH --job-name=hjepa_official_eval
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Official planning evaluation.  POLICY=<ckpt path or run dir>  EVALCFG=<config/eval name>  OUTDIR=<results dir>  SEED=<planner seed>
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}   # shared nodes: render on the GPU Slurm gave us, not EGL device 0
case $(hostname -s) in gh107|ga042|gh125|gh113|ga039|ga035|ga020|gl026|ga036|gh101|gh102|gh106|gh107|gh109|gh111|gh112|gh113|gh114|gh118|gh119|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): resubmitting myself (Nov 20: self-requeue, no watcher needed)"; sbatch --job-name=${SLURM_JOB_NAME:-eval} --nice=0 "$0" >/dev/null 2>&1; exit 99;; esac
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0
# The chunked eval resumes from its per-task chunk files, so an abort (rc 134, intermittent at a World re-creation in 3-level evals)
# only costs the task in progress: retry in-process 3 times; the abort is tied to the GPU slot, so the job-level requeue (l3_eval_requeue.sh) handles the rest.
for attempt in 1 2 3; do
  /scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:?} policy=${POLICY:?} seed=${SEED:-42} output.dir=${OUTDIR:?} ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|tasks |rror|Traceback|metrics|Could not|override|struct|Key policy call number: 1$|[Aa]bort|[Aa]ssert|terminate|what\(\)|[Ff]atal|[Ss]egmentation|Killed|CUDA|EGL|mujoco|MuJoCo|free\(\)|corrupt|double free|invalid pointer"
  rc=${PIPESTATUS[0]}; [ $rc -ne 134 ] && break; echo "attempt $attempt aborted (rc=134) after ${SECONDS}s; resuming from the completed chunks"
done
LOGF=/scratch/js16012/H-JEPA_official/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out
FIRST_EXC=$(awk '/Traceback/{t++} t==1 && /^[A-Za-z_.]*(Error|Exception)/{print; exit}' "$LOGF" 2>/dev/null)   # Nov 21: the renderer's teardown prints EGLError after ANY crash; only a first-traceback EGLError is a node problem
if [ $rc -ne 0 ] && [ -f "$LOGF" ] && [[ "$FIRST_EXC" == *EGLError* ]] && [ "${EGL_RETRY:-0}" -lt 3 ]; then   # Nov 20: EGL failures are node-specific; resubmit up to 3 times
  echo "EGL failure on $(hostname -s): resubmitting (retry $((${EGL_RETRY:-0}+1)))"; sbatch --job-name=${SLURM_JOB_NAME} --nice=0 --export=ALL,EGL_RETRY=$((${EGL_RETRY:-0}+1)) "$0" >/dev/null 2>&1
fi
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
