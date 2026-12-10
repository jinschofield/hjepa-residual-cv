#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/js16012/hjepa_vision_demo/%x_%j.out
# Dec 9 demo sweep, packed: 8 processes x 4 threads; process r runs the tasks whose index mod 16 is r (PAR=0: even r, PAR=1: odd r).
# Same evaluation as sweep.sbatch (ant_l2_seg, planner seed 42, budget 350, per-task seeds), with the read-only hooks.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 LP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export HJEPA_MUJOCO_GL=osmesa MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
P=/scratch/js16012/envs/hjepa/bin/python; D=/scratch/js16012/hjepa_vision_demo; H=$HJEPA_HOME; A=${ARM:?}
for r in $(seq ${PAR:?} 2 15); do
  O=$D/runs/sweep_$A/shard_r$r; mkdir -p $O
  ( export HJEPA_SHARD=$r/16 HJEPA_WPLOG=$O/wplog HJEPA_WPLOG_ON=1
    $P $D/run_demo.py $O/steplog.pt --config-name ant_l2_seg policy=$H/ckpts/ant/$A/seed42/${A}_object.ckpt seed=42 output.dir=$O solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu > $O/log.txt 2>&1 ) &
done
wait; echo "all done"; ls $D/runs/sweep_$A/shard_r*/chunks | head -60
