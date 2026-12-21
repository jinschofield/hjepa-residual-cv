#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
#SBATCH --time=04:00:00
# Level-1 latent caches (val, train) of the Reacher base model, for the top-level trainings.
source /scratch/js16012/burst_reacher/jobs/common.sh; source $K/jobs/gl.sh; cd $R/h_jepa; E=reacher; CK=$HJEPA_HOME/ckpts/$E/${E}_hjepa_l2/seed42/${E}_hjepa_l2_object.ckpt
[ -f $HJEPA_HOME/ckpts/$E/${E}_hjepa_l2/seed42/DONE ] || { echo "base model not finished"; exit 5; }; mkdir -p $HJEPA_HOME/l3cache
for sp in val train; do o=$HJEPA_HOME/l3cache/${E}_l1_$sp.pt; [ -f $o ] || $P l3_cache.py --split $sp --pretrained $CK --config ${E}_hjepa_l2 --level 1 --out $o 2>&1 | grep -v -i warn | tail -3; done
ls -la $HJEPA_HOME/l3cache/${E}_l1_val.pt $HJEPA_HOME/l3cache/${E}_l1_train.pt && echo "rc=0 cache done"
