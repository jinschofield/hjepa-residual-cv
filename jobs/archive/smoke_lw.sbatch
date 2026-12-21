#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: CPU smoke test of the freezing control: a fixed-stride top level on a lower level that was trained alone (LeWM), 40 steps, AntMaze and Push-T.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
H=$HJEPA_HOME; cd /scratch/js16012/H-JEPA_official/h_jepa; rm -rf /scratch/js16012/tmp/bypass/smoke_lw; rc=0
for env in ant pusht; do CP=${env}_
  /scratch/js16012/envs/hjepa/bin/python train_l3.py --name smoke_$env --seed 42 --mode fixed --stride 2 --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}lewm/seed42/${CP}lewm_object.ckpt --cache $H/l3cache/${CP}lewm_l1_train.pt --val_cache $H/l3cache/${CP}lewm_l1_val.pt --out_root /scratch/js16012/tmp/bypass/smoke_lw --epochs 1 --steps_per_epoch 40 2>&1 | grep -v -i "warn\|deprecat" | grep -E "step|epoch|rror|Trace|saved|mode fixed" | tail -8 | cut -c1-500
  [ ${PIPESTATUS[0]} -eq 0 ] && ls /scratch/js16012/tmp/bypass/smoke_lw/smoke_$env/seed42/*_object.ckpt >/dev/null 2>&1 && echo "SMOKE_OK $env" || { echo "SMOKE_FAIL $env"; rc=1; }
done
exit $rc
