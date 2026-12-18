#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=bm16_rh_evsmoke
#SBATCH --output=/scratch/js16012/tmp/bypass/bm16/logs/%x_%j.out
# Dec 17: CPU smoke of the residual-only evaluation units: head/twin encoder check for all eight cells, head load through the planner hook
# with one FourRoom far task per head kind (Push-T/Cube planners need CUDA, so only their heads are loaded and checked).
D=/scratch/js16012/tmp/bypass/bm16; source $D/common.sh; export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16; rc=0; SECONDS=0; rm -f $D/SMOKE_OK_rhev
for m in cube_l2o_fact_fixed2_resid fourroom_l2o_fact_fixed2_resid l2o_fact_fixed2_resid pusht_l2o_fact_fixed2_resid; do for k in qrl t2g; do dcell $m $k; e=$(envof $m)
  [ -f $HEAD ] && enccheck $HEAD $H/ckpts/$e/${m}_fd2/seed42/${m}_fd2_object.ckpt || { echo "FAIL $m $k"; rc=1; }
  $P -c "import sys, importlib.util as u; s=u.spec_from_file_location('h', '$LIB'); M=u.module_from_spec(s); s.loader.exec_module(M); h, ck = M.load_head('$HEAD', kind='$k'); print('LOAD OK $m $k', type(h).__name__)" 2>&1 | tail -1 | cut -c1-200; done; done
export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH; cd $R/h_jepa
m=fourroom_l2o_fact_fixed2_resid; tw=$H/ckpts/fourroom/${m}_fd2/seed42/${m}_fd2_object.ckpt
for k in qrl t2g; do dcell $m $k; o=$D/smoke_ff/${m}_$k; rm -rf $o
  DISTCOST=$HEAD DISTCOST_KIND=$k DISTCOST_W=1 DISTCOST_POW=$POW DISTCOST_ONLY=$ONLY DISTCOST_LIB=$LIB $P eval.py --config-name fourroom_l2_seg policy=$tw seed=42 output.dir=$o $FAR eval.eval_budget=50 eval.num_eval=1 solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu 2>&1 | grep -v -i "warn\|deprecat" | grep -E "distance cost|rror|Traceback|Killed" | cut -c1-200
  [ -f $o/metrics.yaml ] && echo "EVAL SMOKE OK $k at ${SECONDS}s" || { echo "EVAL SMOKE FAIL $k"; rc=1; }; done
[ $rc = 0 ] && date > $D/SMOKE_OK_rhev; echo "rc=$rc"; exit $rc
