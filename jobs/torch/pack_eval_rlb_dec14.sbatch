#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 14: residual-bottom (rlb) twins trained on Bursting (wave 2, checkpoints copied to burst_results/ckpts, symlinked into hjepa_home/ckpts),
# evaluated on Torch at training seeds 43/44 (D7). NAME (twin), ENV, EVALCFG; planner seeds 42 43 44 as three processes on one GPU.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; POLICY=$H/ckpts/${ENV:?}/${NAME:?}/seed42/${NAME}_object.ckpt
[ -f $POLICY ] || { echo "no policy $POLICY"; exit 5; }; cd $R/h_jepa; SECONDS=0; pids=""
for s in 42 43 44; do o=$H/results/$NAME/${EVALCFG:?}/p$s; [ -f $o/metrics.yaml ] && continue; mkdir -p $o
  ( for attempt in 1 2 3; do /scratch/js16012/envs/hjepa/bin/python eval.py --config-name $EVALCFG policy=$POLICY seed=$s output.dir=$o 2>&1 | grep --line-buffered -E "success_rate|rror|Traceback|Killed|CUDA|EGL" | sed -u "s|^|[$NAME p$s] |"; r=${PIPESTATUS[0]}; [ $r -ne 134 ] && break; done; exit $r ) & pids="$pids $!"
done
rc=0; for p in $pids; do wait $p || rc=1; done; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
