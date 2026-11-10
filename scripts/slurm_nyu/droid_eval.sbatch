#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=l40s_public,a100_cds,h200_cds,h200_public
#SBATCH --gres=gpu:1
#SBATCH --job-name=droid_eval
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Offline DROID planning eval (16 clips, open loop).  POLICY=<object ckpt>  OUTDIR=<results dir>  SEED=<planner seed>  [EVALCFG=droid_l2]
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0
/scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:-droid_l2} policy=${POLICY:?} seed=${SEED:-1} output.dir=${OUTDIR:?} hydra.run.dir=${OUTDIR}/hydra ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "^ep |Frechet|ATE|episodes in|rror|Traceback|clips "
rc=${PIPESTATUS[0]}; echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
