#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 13 T2G study, CPU smoke: unit tests + 30-episode caches + tiny T2G and QRL heads for all 8 units (twin hash checks), then the
# FourRoom planner on CPU (2 tasks, planner seed 42) with (a) plain + T2G smoke head (replace, pow 1), (b) both + QRL smoke head (add, pow 2),
# (c) both + T2G far_c3 overrides. Writes SMOKE_OK on success.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 RESUB=1 SMOKE=1 DEV=cpu KINDS="t2g qrl"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
D=/scratch/js16012/tmp/bypass/t2g; source $D/units.sh; rm -f $D/SMOKE_OK; SECONDS=0
rm -rf $H/distheads_t2g_smoke $H/l3cache/t2g_*_smoke_*.pt; for u in $UNITS_ALL; do urow $u; rm -rf $H/results/$TWIN/*_dc_t2g_smoke $H/results/$TWIN/*_dc_qrl_smoke_t2gstudy; done
bash $D/train.sbatch; r=$?; echo "SMOKE STEP train: rc=$r"; [ $r -eq 0 ] || { echo "SMOKE FAIL"; exit 1; }
for u in $UNITS_ALL; do urow $u; for k in t2g qrl; do f=$(hpath $k).json; [ -f $f ] && $P -c "import json,sys; m=json.load(open(sys.argv[1])); v=m['val']; print('HEADVAL', sys.argv[2], sys.argv[3], m['din'], m['train_cfg'].get('n_clips'), round(v['spearman_head_vs_steps'],3), round(v['spearman_latent_vs_steps'],3), v.get('rank_long',{}).get('head_acc_long'), v.get('rank_long',{}).get('latent_acc_long'))" $f $u $k; done; done
CPUO="solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu"
FAR="load_eval_trajs_path=assets/eval_trajs/fourroom_far/fourroom_tp35_cross3_goal115_n50_d1.pt eval.goal_offset_steps=92 eval.eval_budget=322"
pids=""
( FULL=fourroom_l2o_fixed2 KIND=t2g EVALCFG=fourroom_l2_seg OVERRIDES="$CPUO" bash $D/eval.sbatch 2>&1 | sed -u "s/^/[plain-t2g] /" ) & pids="$pids $!"
( FULL=fourroom_l2o_fact_uni_resid KIND=qrl EVALCFG=fourroom_l2_seg OVERRIDES="$CPUO" bash $D/eval.sbatch 2>&1 | sed -u "s/^/[both-qrl] /" ) & pids="$pids $!"
( FULL=fourroom_l2o_fact_uni_resid KIND=t2g EVALCFG=fourroom_l2_seg TAG=far_c3 OVERRIDES="$CPUO $FAR" bash $D/eval.sbatch 2>&1 | sed -u "s/^/[both-t2g-far] /" ) & pids="$pids $!"
for p in $pids; do wait $p || true; done
ok=1; for x in fourroom_l2o_fixed2_fd2/fourroom_l2_seg_dc_t2g_smoke fourroom_l2o_fact_uni_resid_fd2/fourroom_l2_seg_dc_qrl_smoke fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_t2g_smoke; do
  f=$H/results/$x/p42/metrics.yaml; [ -f $f ] && echo "OK $x $(grep ^success_rate $f)" || { echo "MISSING $x"; ok=0; }; done
grep -h "eval_budget\|goal_offset" $H/results/fourroom_l2o_fact_uni_resid_fd2/far_c3_dc_t2g_smoke/p42/eval_config.yaml 2>/dev/null
echo "elapsed ${SECONDS}s"; [ $ok = 1 ] && { date > $D/SMOKE_OK; echo "SMOKE PASS"; exit 0; } || { echo "SMOKE FAIL"; exit 1; }
