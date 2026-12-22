#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=03:59:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 22: AWM fine-tune (Agrawal et al. 2025, Alg. 3; awm.py) of the plain top level, one process per environment on ONE GPU (no placeholder process).
# SPECS = "env:lambda_z:lambda_a env:lambda_z:lambda_a ..."   EPOCHS (default 1) from the trained plain checkpoint at a CONSTANT learning rate of 1e-5 (the official AWM code has no scheduler; corrected at 13:55 on Dec 22).
# Idempotent: an arm with DONE is skipped.  After a requeue an arm continues from its own resume.pt, so --init_from is then left out
# (train_l3 loads --init_from AFTER resume.pt, which would put the plain weights back), and the radii come from the AWM_EPS_FILE.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
H=$HJEPA_HOME; W=/scratch/js16012/tmp/bl22/awm; cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0; pids=""; names=""
for spec in ${SPECS:?}; do E=${spec%%:*}; r=${spec#*:}; LZ=${r%%:*}; LA=${r#*:}
  P=${E}_; C=${E}_l1; [ $E = ant ] && { P=""; C=l1; }; base=${P}l2o_fixed2; name=${base}_awm; run=$H/ckpts/$E/$name/seed42; names="$names $E/$name"
  [ -f $run/DONE ] && { echo "already finished: $name"; continue; }
  INIT="--init_from $H/ckpts/$E/$base/seed42/${base}_object.ckpt"; [ -f $run/resume.pt ] && { INIT=""; echo "[$name] continuing from its own resume.pt"; }
  ( AWM_EPS_FILE=$W/eps_$name.json /scratch/js16012/envs/hjepa/bin/python train_l3.py --name $name --seed 42 --mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --config ${E}_hjepa_l2_seg \
      --pretrained $H/ckpts/$E/${E}_hjepa_l2/seed42/${E}_hjepa_l2_object.ckpt --cache $H/l3cache/${C}_train.pt --val_cache $H/l3cache/${C}_val.pt --out_root $H/ckpts/$E $INIT \
      --epochs ${EPOCHS:-1} --lr 1e-5 --const_lr --awm_z $LZ --awm_a $LA --log_every 2000 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | sed -u "s/^/[$name] /"; exit ${PIPESTATUS[0]} ) & pids="$pids $!"
done
( while sleep 600; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; done ) & mon=$!
rc=0; for p in $pids; do wait $p || rc=1; done; kill $mon 2>/dev/null
for n in $names; do [ -f $H/ckpts/$n/seed42/DONE ] && echo "DONE $n" || { echo "NOT DONE $n"; rc=1; }; done
echo "elapsed=${SECONDS}s rc=$rc"; exit $rc
