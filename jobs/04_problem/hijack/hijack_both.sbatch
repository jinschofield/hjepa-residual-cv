#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs
#SBATCH --cpus-per-task=96
#SBATCH --mem=180G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/js16012/tmp/bypass/hijack/%x_%j.out
# Dec 9 hijack test, both arms in one job: one process per (arm, AntMaze task) (OSMesa multi-chunk bug), 48 at a time x 2 threads. PAIRS = "arm:task ..."; SNAP=1 -> CODE_SNAP execution.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
P=/scratch/js16012/envs/hjepa/bin/python; R=/scratch/js16012/tmp/bypass/hijack; H=$HJEPA_HOME
for pr in ${PAIRS:?}; do
  A=${pr%%:*}; t=${pr##*:}; S=""; case $A in *_snap) S=1; A=${A%_snap};; esac
  while [ $(jobs -rp | wc -l) -ge ${NPAR:-48} ]; do wait -n; done
  TAG=$A; [ -n "$S" ] && TAG=${A}_snap
  O=$R/runs/$TAG/t$(printf %02d $t); [ -e $O/log.txt ] && { echo "skip $TAG $t (started elsewhere)"; continue; }; mkdir -p $O
  ( export HJEPA_SHARD=$t/50 HJEPA_WPLOG=$O/wplog HJEPA_WPLOG_ON=1 HIJACK_OUT=$O/hijack.pt
    [ -n "$S" ] && export CODE_SNAP=1 CODE_SNAP_LEVEL=2 CODE_SNAP_N=1000000000
    $P $R/hijack_run.py $O/steplog.pt --config-name ant_l2_seg policy=$H/ckpts/ant/$A/seed42/${A}_object.ckpt seed=42 output.dir=$O solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu > $O/log.txt 2>&1; echo "$(date +%T) $TAG task $t rc $?" ) &
done
wait; echo "all done"
