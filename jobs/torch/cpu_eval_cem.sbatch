#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=14G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%A_%a.out
# Dec 1: one planner seed of one model, evaluated on CPU nodes (Push-T renders without a GPU).  An array of K jobs shares the 50 tasks (HJEPA_SHARD=i/K);
# the job without an array index finishes any task left over and writes metrics.yaml.  ENV, FULL, HELD, EVALCFG, TAG (output subfolder), SEED, OVERRIDES.
export HJEPA_WPLOG_ON=1 HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
# Dec 9: MuJoCo environments (cube, scene, ant) need the OSMesa shim on CPU nodes (memory torch-cpu-software-rendering.md); FourRoom and Push-T do not.
case ${ENV:-} in cube|scene|ant) export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:$LD_LIBRARY_PATH;; esac
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; T=${FULL:?}_fd${HELD:-2}; POLICY=$H/ckpts/${ENV:?}/$T/seed42/${T}_object.ckpt; s=${SEED:-42}; o=$H/results/$T/${TAG:?}/p$s
[ -f $POLICY ] || { echo "twin missing: $POLICY"; exit 2; }
[ -f $o/metrics.yaml ] && { echo "done: $o"; exit 0; }
[ -n "$SLURM_ARRAY_TASK_ID" ] && export HJEPA_SHARD=$SLURM_ARRAY_TASK_ID/${SHARDS:?}
export HJEPA_WPLOG=$o/wplog; mkdir -p $o; cd $R/h_jepa; SECONDS=0
/scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/cem_eval_wrap.py --config-name ${EVALCFG:?} policy=$POLICY seed=$s output.dir=$o solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "BUILT solver|success_rate|rror|Traceback|shard|Killed"
rc=${PIPESTATUS[0]}; echo "rc=$rc elapsed=${SECONDS}s shard=${HJEPA_SHARD:-all}"; exit $rc
