#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 1: the evaluation step of the kit self-test alone: one Push-T task from the unpacked archive, using only the kit's data.
K=/scratch/js16012/burst_kit; T=/scratch/js16012/tmp/kit_selftest; P=/scratch/js16012/envs/hjepa/bin/python; D=$K/data
export HJEPA_HOME=$K/data TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= HJEPA_DEVICE=cpu SDL_VIDEODRIVER=dummy LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
cd $T/H-JEPA_official/h_jepa; rm -rf $T/eval; SECONDS=0
$P eval.py --config-name pusht_l2_seg policy=$D/ckpts/pusht/pusht_l2o_fixed2/seed42/pusht_l2o_fixed2_object.ckpt seed=42 output.dir=$T/eval eval.num_eval=1 solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu 2>&1 | grep -v -i "warn\|deprecat" | grep -E "success_rate|rror|Traceback|No such file" | tail -5 | cut -c1-300
ls $T/eval/chunks/ 2>/dev/null; echo "KIT_EVAL ${SECONDS}s"
