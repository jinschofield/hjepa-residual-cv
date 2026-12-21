# Dec 9. Body of cem_eval.sbatch: LeWM's CEM planner on our single-level models of environment E (ordinary and residual),
# planner seeds 42 43 44, all processes packed on one GPU. Results: $H/results/<model>/<eval config>_lewmcem[_o25|_hard_o25]/p<seed>.
# Optional: MODELS (default "<E>_lewm <E>_lewm_resid"), SEEDS, CEM_EXTRA (extra hydra overrides), DEV=cpu (smoke on CPU).
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh
lwrow ${E:?} || exit 9; SEEDS=${SEEDS:-42 43 44}; MODELS=${MODELS:-${E}_lewm ${E}_lewm_resid}; SECONDS=0
cd $R/h_jepa || exit 2; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
stage "LeWM CEM on $E ($MODELS) on $(cat /proc/sys/kernel/hostname) job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed "s/^/[gpu $(date +%H:%M)] /"; done ) & mon=$!
trap 'kill $mon 2>/dev/null' EXIT
[ -f assets/eval_trajs/$TASKDIR/$TASKFILE ] || { echo "missing task file assets/eval_trajs/$TASKDIR/$TASKFILE"; exit 7; }
case $E in cube|scene|reacher|ant) [ "${DEV:-cuda}" = cpu ] && export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=${GL_SHIMS:-$S/burst_reacher/shims}/osmesa_shim:${GL_SHIMS:-$S/burst_reacher/shims}/libgl_shim:$LD_LIBRARY_PATH || gl_pick;; esac
if [ $E = reacher ]; then VARIANTS="_o25:0.05 _hard_o25:0.015"; else VARIANTS=":"; fi
rc=0; pids=""; ran=""
for n in $MODELS; do ck=$(cem_ckpt $E $n) || { echo "$n: no checkpoint (with normalizer.pt) here or in the bundle; skipped"; continue; }; ran="$ran $n"
  echo "$n: $ck"
  for v in $VARIANTS; do tag=${v%%:*}; tol=${v##*:}
    for s in $SEEDS; do o=${LW_RESROOT:-$H/results}/$n/$EVALCFG$CEM_TAG$tag/p$s; [ -f $o/metrics.yaml ] && { echo "done: $n $EVALCFG$CEM_TAG$tag p$s"; continue; }; mkdir -p $o
      ( [ -n "$tol" ] && export REACHER_QPOS_TOL=$tol
        $P eval.py --config-name $EVALCFG policy=$ck seed=$s output.dir=$o $CEM_OVR solver.device=${DEV:-cuda} ${CEM_EXTRA:-} 2>&1 \
          | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -E "success_rate|tasks [0-9]|rror|Traceback|EGL|CUDA|Killed" | sed -u "s/^/[$n$tag p$s] /" | cut -c1-240
        exit ${PIPESTATUS[0]} ) & pids="$pids $!"
    done
  done
done
for p in $pids; do wait $p || rc=1; done
for n in $ran; do for v in $VARIANTS; do tag=${v%%:*}
  echo "RESULT $n $EVALCFG$CEM_TAG$tag: $(for s in $SEEDS; do grep -h ^success_rate ${LW_RESROOT:-$H/results}/$n/$EVALCFG$CEM_TAG$tag/p$s/metrics.yaml 2>/dev/null | awk '{printf "%s ",$2}'; done)"
done; done
echo "rc=$rc elapsed=${SECONDS}s"; exit $rc
