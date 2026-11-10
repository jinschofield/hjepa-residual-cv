#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,h200_cds,l40s_public,h200_public
#SBATCH --gres=gpu:1
#SBATCH --job-name=hjepa_eval_pack
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Several Push-T planning evals concurrently on one GPU (they are batch-1 planners on a small model).  PACK=<file>; one eval per line:
#   NAME \t POLICY \t EVALCFG \t OUTDIR \t SEED \t OVERRIDES \t EXTRA_ENV   (OVERRIDES / EXTRA_ENV may be empty; EXTRA_ENV is "K=V K=V")
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
case $(hostname -s) in gh101|gh102|gh107|gh109|gh111|gh113|gh114|gh118|gh120|gh121|gh131|gh132) echo "bad node $(hostname -s): bailing out"; exit 3;; esac
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0; pids=(); names=()
while IFS='|' read -r NAME POLICY EVALCFG OUTDIR SEED OVERRIDES EXTRA; do
  [ -n "$NAME" ] || continue
  ( for attempt in 1 2 3; do env $EXTRA /scratch/js16012/envs/hjepa/bin/python eval.py --config-name $EVALCFG policy=$POLICY seed=$SEED output.dir=$OUTDIR $OVERRIDES 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | sed "s/^/[$NAME] /"; rc=${PIPESTATUS[0]}; [ $rc -ne 134 ] && break; echo "[$NAME] attempt $attempt aborted (rc=134); resuming"; done; echo "[$NAME] rc=$rc elapsed=${SECONDS}s"; exit $rc ) &
  pids+=($!); names+=($NAME)
done < "${PACK:?}"
fail=0; for i in "${!pids[@]}"; do wait ${pids[$i]} || { echo "FAILED ${names[$i]}"; fail=1; }; done
echo "pack rc=$fail elapsed=${SECONDS}s"; exit $fail
