#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --job-name=b22_awm_smoke
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/tmp/bl22/awm/logs/%x_%j.out
# Dec 22: CPU smoke test of the AWM fine-tune (awm.py + the opt-in hook in train_l3.py), 30 steps each:
#   (a) default path (no AWM flag) from the plain weights, (b) AWM with the navigation scales in AntMaze, (c) AWM with the manipulation scales in Push-T, (d) (b) again to check the radii file is read back.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= TL_DEV=cpu
P=/scratch/js16012/envs/hjepa/bin/python; H=$HJEPA_HOME; W=/scratch/js16012/tmp/bl22/awm; O=$W/smoke_ckpts; rm -rf $O $W/smoke_eps_*.json
cd /scratch/js16012/H-JEPA_official/h_jepa
F="--seed 42 --mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --out_root $O --epochs 1 --steps_per_epoch 30 --log_every 10 --lr 1e-5"
CA="--config ant_hjepa_l2_seg --pretrained $H/ckpts/ant/ant_hjepa_l2/seed42/ant_hjepa_l2_object.ckpt --cache $H/l3cache/l1_val.pt --val_cache $H/l3cache/l1_val.pt --init_from $H/ckpts/ant/l2o_fixed2/seed42/l2o_fixed2_object.ckpt"
CP="--config pusht_hjepa_l2_seg --pretrained $H/ckpts/pusht/pusht_hjepa_l2/seed42/pusht_hjepa_l2_object.ckpt --cache $H/l3cache/pusht_l1_val.pt --val_cache $H/l3cache/pusht_l1_val.pt --init_from $H/ckpts/pusht/pusht_l2o_fixed2/seed42/pusht_l2o_fixed2_object.ckpt"
run() { n=$1; shift; echo "=== $n: $*"; AWM_EPS_FILE=$W/smoke_eps_$n.json $P train_l3.py --name $n $F "$@" 2>&1 | grep -v -i "warn\|deprecat" | grep -E "step |AWM|initialised|rror|Trace|saved|File|line |assert" | cut -c1-420; echo "$n rc=${PIPESTATUS[0]}"; }
run smoke_default $CA
run smoke_awm_nav $CA --awm_z 0.20 --awm_a 0.08
run smoke_awm_man $CP --awm_z 0.05 --awm_a 0.02
rm -rf $O/smoke_awm_nav; run smoke_awm_nav $CA --awm_z 0.20 --awm_a 0.08
ls $O/smoke_awm_nav/seed42 $O/smoke_awm_man/seed42 2>/dev/null | tr '\n' ' '; cat $W/smoke_eps_smoke_awm_nav.json $W/smoke_eps_smoke_awm_man.json; echo; echo "elapsed=${SECONDS}s"
