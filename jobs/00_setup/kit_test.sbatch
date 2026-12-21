#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 1: rebuild the Bursting kit's code archive from today's code, then prove the kit is self-contained: unpack it in an empty folder and run 40 training
# steps and one Push-T evaluation task using ONLY the kit's data (statistics-only training file, kit checkpoints).  CPU only; no Torch data path is used.
K=/scratch/js16012/burst_kit; R=/scratch/js16012; T=/scratch/js16012/tmp/kit_selftest; P=/scratch/js16012/envs/hjepa/bin/python
H=/scratch/js16012/hjepa_home
for e in ant cube fourroom pusht; do for f in normalizer.pt DONE; do [ -f $H/ckpts/$e/${e}_hjepa_l2/seed42/$f ] && cp -n $H/ckpts/$e/${e}_hjepa_l2/seed42/$f $K/data/ckpts/$e/${e}_hjepa_l2/seed42/; done; done
mkdir -p $K/data/eval_trajs/pusht $K/data/eval_trajs/ogbench; cp -n $H/eval_trajs/pusht/goal_offset_75_val.pt $K/data/eval_trajs/pusht/; cp -n $H/eval_trajs/ogbench/goal_offset_20_pickup_val.pt $K/data/eval_trajs/ogbench/
cd $R; [ -f $K/code_nov29.tar.gz ] || mv -f $K/code.tar.gz $K/code_nov29.tar.gz 2>/dev/null
tar czf $K/code.tar.gz --exclude='H-JEPA_official/logs' --exclude='.git' --exclude='__pycache__' --exclude='*.bak*' --exclude='H-JEPA_official/outputs' --exclude='wandb' --exclude='*.ckpt' --exclude='*.h5' --exclude='*.npz' --exclude='*.mp4' --exclude='*.gif' \
  --exclude='H-JEPA_official/h_jepa/assets/eval_trajs/ant' --exclude='H-JEPA_official/h_jepa/assets/eval_trajs/fourroom' --exclude='H-JEPA_official/h_jepa/assets/eval_trajs/humanoid' --exclude='H-JEPA_official/h_jepa/assets/eval_trajs/scene' \
  --exclude='H-JEPA_official/h_jepa/assets/eval_trajs/pusht/goal_offset_1*' --exclude='H-JEPA_official/h_jepa/assets/eval_trajs/pusht/goal_offset_2*' --exclude='H-JEPA_official/h_jepa/assets/eval_trajs/ogbench/*late*' H-JEPA_official 2>&1 | tail -2
ls -la $K/code.tar.gz | awk '{printf "code.tar.gz %.0f MB\n",$5/1e6}'; tar tzf $K/code.tar.gz | grep -c "" ; tar tzf $K/code.tar.gz | grep -E "eval_trajs/.*\.pt$" | head
rm -rf $T; mkdir -p $T; tar xzf $K/code.tar.gz -C $T; ln -sfn $K/data/eval_trajs $T/H-JEPA_official/h_jepa/assets/eval_trajs; cd $T/H-JEPA_official/h_jepa
export HJEPA_HOME=$K/data TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= TL_DEV=cpu HJEPA_DEVICE=cpu SDL_VIDEODRIVER=dummy LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH; D=$K/data
COMMON="--mode fixed --stride 2 --d_min 2 --d_max 2 --level 2 --config pusht_hjepa_l2_seg --pretrained $D/ckpts/pusht/pusht_hjepa_l2/seed42/pusht_hjepa_l2_object.ckpt --cache $D/l3cache/pusht_l1_train.pt --val_cache $D/l3cache/pusht_l1_val.pt --out_root $T/ckpts --init_from $D/ckpts/pusht/pusht_l2o_fixed2/seed42/pusht_l2o_fixed2_object.ckpt"
$P train_l3.py --name smoke --seed 42 $COMMON --wp_coeff 0.1 --wp_every 8 --wp_states 32 --wp_inner 12 --wp_unroll 3 --epochs 2 --steps_per_epoch 40 --ckpt_every 20 --log_every 20 2>&1 | grep -v -i "warn\|deprecat" | grep -E "^\[Epoch|^epoch|rror|Trace|saved" | cut -c1-260
echo "KIT_TRAIN rc=${PIPESTATUS[0]}"
$P train_l3.py --name smoke --seed 42 $COMMON --wp_coeff 0.1 --wp_every 8 --wp_states 32 --wp_inner 12 --wp_unroll 3 --epochs 3 --steps_per_epoch 40 --ckpt_every 20 --log_every 20 2>&1 | grep -E "starting at epoch|resum|^epoch|rror|Trace" | cut -c1-200
echo "KIT_RESUME rc=${PIPESTATUS[0]}"; SECONDS=0
$P eval.py --config-name pusht_l2_seg policy=$D/ckpts/pusht/pusht_l2o_fixed2/seed42/pusht_l2o_fixed2_object.ckpt seed=42 output.dir=$T/eval eval.num_eval=1 solver.solvers.level1.device=cpu solver.solvers.level2.device=cpu 2>&1 | grep -v -i "warn\|deprecat" | grep -E "success_rate|rror|Traceback|No such file" | tail -5 | cut -c1-300
ls $T/eval/chunks/ 2>/dev/null; echo "KIT_EVAL ${SECONDS}s"
