#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=32 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
cd /scratch/js16012/H-JEPA_official/h_jepa; T=pusht_l2o_fact_uni_resid_fd2; o=/scratch/js16012/tmp/bypass/cpu_eval_smoke_out; rm -rf $o; mkdir -p $o; SECONDS=0
/scratch/js16012/envs/hjepa/bin/python eval.py --config-name pusht_l2_seg policy=/scratch/js16012/hjepa_home/ckpts/pusht/$T/seed42/${T}_object.ckpt seed=42 output.dir=$o eval.num_eval=2 solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu 2>&1 | grep -v -i "warn\|deprecat" | tail -25 | cut -c1-300
echo "CPU_EVAL_END ${SECONDS}s"; ls $o $o/chunks 2>/dev/null | head
