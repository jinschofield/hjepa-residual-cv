#!/bin/bash
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --requeue
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 6 ablation, AntMaze: the length loss WITHOUT the length input (the predictor always sees length 2). TSEED = 42 | 43 | 44.
# Trains the top level (same recipe as l2o_rand_uni + --no_dur_input), makes the length-2 evaluation twin, evaluates 3 planner seeds.
source /scratch/js16012/burst_reacher/jobs/common.sh; H=$HJEPA_HOME; cd $R/h_jepa; SECONDS=0
T=${TSEED:?}; N=l2o_rand_uni_ndi; [ $T != 42 ] && N=${N}_ts$T
export TRAIN_SEED=$T
if [ ! -f $H/ckpts/ant/$N/seed42/DONE ]; then
  $P train_l3.py --name $N --seed 42 --mode random --d_min 1 --d_max 3 --hist "1:0.34;2:0.33;3:0.33" --level 2 --config ant_hjepa_l2_seg \
    --pretrained $H/ckpts/ant/ant_hjepa_l2/seed42/ant_hjepa_l2_object.ckpt --cache $H/l3cache/l1_train.pt --val_cache $H/l3cache/l1_val.pt \
    --no_dur_input --out_root $H/ckpts/ant 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -iE "length input|epoch|rror|Traceback|saved|Killed" | cut -c1-300
fi
[ -f $H/ckpts/ant/$N/seed42/${N}_object.ckpt ] || { echo "training failed"; exit 3; }
HJEPA_CKPT_ENV=ant CKPT_SEED=42 $P make_forced_dur.py $N ${N}_fd2 2 2>&1 | grep -v -i warn | tail -2
echo "trained and twinned in ${SECONDS}s"
export FULL=${N}_fd2 EVALCFG=ant_l2_seg TAG=burst
bash -c "source /scratch/js16012/burst_reacher/jobs/common.sh; $(sed -n '/^export MUJOCO_GL/,$p' /scratch/js16012/burst_reacher/jobs/b_ant_eval.sbatch)"
