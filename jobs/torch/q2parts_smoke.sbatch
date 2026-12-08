#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short,cs
#SBATCH --cpus-per-task=16
#SBATCH --mem=14G
#SBATCH --time=00:50:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 7 smoke for QUEUE_OVERRIDE_PARTS: ONE FourRoom task (shard 0 of 50) per setting, same command as cpu_eval_wp.sbatch.  Writes only under .../smk_<tag>/.
export HJEPA_WPLOG_ON=1 HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; FULL=fourroom_l2o_rand_uni; T=${FULL}_fd2; POLICY=$H/ckpts/fourroom/$T/seed42/${T}_object.ckpt
export QUEUE_OVERRIDE=$H/ckpts/fourroom/$FULL/seed42/len2_queue.pt HJEPA_SHARD=0/50
[ -f $POLICY ] && [ -f $QUEUE_OVERRIDE ] || { echo "missing policy or queue file"; exit 2; }
cd $R/h_jepa; fail=0
for pair in "q2m mean" "q2b box" "q2mb mean+box" "q2s std"; do
  set -- $pair; o=$H/results/$T/smk_$1/p42; case $o in */smk_*/p42) rm -rf $o;; esac; mkdir -p $o
  export QUEUE_OVERRIDE_PARTS=$2 HJEPA_WPLOG=$o/wplog; SECONDS=0; echo "== SMOKE $1 parts=$2"
  /scratch/js16012/envs/hjepa/bin/python eval.py --config-name fourroom_l2_seg policy=$POLICY seed=42 output.dir=$o solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|wplog|rror|Traceback|oracle|shard|Killed|queue override"
  rc=${PIPESTATUS[0]}; echo "== END $1 rc=$rc elapsed=${SECONDS}s"; [ $rc = 0 ] || fail=1
done
exit $fail
