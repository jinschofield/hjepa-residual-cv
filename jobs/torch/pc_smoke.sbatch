#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 5: CPU smoke test of the planner's position cost (POSCOST) before any GPU run: one task, a short budget, the real planner.
# ENV, FULL (base model), EVALCFG.  Passes if the run prints the "position cost" line and finishes without an error.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; T=${FULL:?}_fd2; POLICY=$H/ckpts/${ENV:?}/$T/seed42/${T}_object.ckpt
export POSCOST=$H/ckpts/$ENV/$FULL/seed42/pos_probe.pt POSCOST_W=1
[ -f $POSCOST ] || { echo "no probe $POSCOST"; exit 4; }; [ -f $POLICY ] || { echo "no twin $T"; exit 5; }
o=/scratch/js16012/tmp/pc_smoke/$ENV; rm -rf $o; mkdir -p $o; cd $R/h_jepa
set -o pipefail
/scratch/js16012/envs/hjepa/bin/python eval.py --config-name ${EVALCFG:?} policy=$POLICY seed=42 output.dir=$o solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu world.num_envs=1 eval.num_eval=1 eval.eval_budget=${BUDGET:-20} +eval.chunk_size=null 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "position cost|success_rate|rror|Traceback|planning horizon" | head -40 | tee $o/log.txt
rc=${PIPESTATUS[0]}; grep -q "position cost" $o/log.txt || { echo "FAIL: no position cost line"; exit 3; }; echo "rc=$rc"; exit $rc
