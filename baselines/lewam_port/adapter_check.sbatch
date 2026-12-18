#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=lewam_adapter
#SBATCH --output=/scratch/js16012/baselines/lewam_port/logs/%x_%j.out
# Plumbing check only: the UNTRAINED smoke checkpoint (4 steps) on NTASK of our Push-T tasks through our harness,
# with a short budget. The success rate printed here means nothing; the check is that the route runs end to end.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy HJEPA_DEVICE=cpu
export LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
PORT=/scratch/js16012/baselines/lewam_port
OUT=$PORT/adapter_check/${SLURM_JOB_ID}
mkdir -p "$OUT"; cd /scratch/js16012/H-JEPA_official/h_jepa || exit 1
SECONDS=0
/scratch/js16012/envs/hjepa/bin/python -W ignore $PORT/eval_lewam_on_hjepa_tasks.py \
    --eval-config pusht_flat --run-dir $PORT/swm_home/checkpoints/smoke_pusht --out "$OUT" \
    --num-eval ${NTASK:-2} --eval-budget ${BUDGET:-40} 2>&1 | grep -v -i "warn\|deprecat" | tail -n 60
rc=${PIPESTATUS[0]}; echo "ADAPTER rc=$rc elapsed=${SECONDS}s"; ls "$OUT" "$OUT/chunks" 2>/dev/null; cat "$OUT/metrics.yaml" 2>/dev/null | head -5
exit $rc
