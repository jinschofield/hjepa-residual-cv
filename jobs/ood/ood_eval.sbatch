#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=14G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%A_%a.out
# Dec 8: OOD level evaluation on CPU (copy of tmp/bypass/cpu_eval_wp.sbatch with the policy and output folder given directly).
# POLICY, EVALCFG, OUT (result folder without /p<seed>), SEED, SHARDS, OVERRIDES, DEVOV (device overrides for the config's solver levels).
export HJEPA_WPLOG_ON=1 HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
R=/scratch/js16012/H-JEPA_official; s=${SEED:?}; o=${OUT:?}/p$s
[ -f ${POLICY:?} ] || { echo "policy missing: $POLICY"; exit 2; }
[ -f $o/metrics.yaml ] && { echo "done: $o"; exit 0; }
[ -n "$SLURM_ARRAY_TASK_ID" ] && export HJEPA_SHARD=$SLURM_ARRAY_TASK_ID/${SHARDS:?}
export HJEPA_WPLOG=$o/wplog; mkdir -p $o; cd $R/h_jepa; SECONDS=0
/scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:?} policy=$POLICY seed=$s output.dir=$o $DEVOV ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|rror|Traceback|Killed" | cut -c1-300
rc=${PIPESTATUS[0]}; echo "rc=$rc elapsed=${SECONDS}s shard=${HJEPA_SHARD:-all}"; exit $rc
