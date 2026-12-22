#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/js16012/tmp/bl22/acid/logs/%x_%j.out
# Dec 22: CPU smoke test of the ACID cost: one Push-T task, a few planner steps, with the cost on.  Fails unless the level-2 weight line is printed.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
H=$HJEPA_HOME; R=/scratch/js16012/H-JEPA_official; E=pusht; FULL=pusht_l2o_fixed2; T=${FULL}_fd2; POLICY=$H/ckpts/$E/$T/seed42/${T}_object.ckpt
export ACID_IDM=$H/ckpts/$E/$FULL/seed42/acid_idm.pt ACID_LAMBDA=0.07
[ -f $ACID_IDM ] || { echo "no inverse model"; exit 4; }
o=/scratch/js16012/tmp/bl22/acid/smoke_out/$SLURM_JOB_ID; mkdir -p $o; cd $R/h_jepa; SECONDS=0
/scratch/js16012/envs/hjepa/bin/python eval.py --config-name pusht_l2_seg policy=$POLICY seed=42 output.dir=$o solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu eval.num_eval=1 solver.solvers.level1.n_steps=4 solver.solvers.level2.n_steps=4 > $o/full.log 2>&1; rc=$?
grep -v -i "warn\|deprecat" $o/full.log | grep -E "ACID|success_rate|rror|Traceback|Killed" | head -40
grep -q "ACID: level 2 call 0" $o/full.log || { echo "SMOKE FAIL: the level-2 weight line is missing"; tail -25 $o/full.log; rc=5; }
grep -q "ACID: level 1" $o/full.log && { echo "SMOKE FAIL: the cost reached level 1"; rc=6; }
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
