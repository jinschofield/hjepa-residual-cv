#!/bin/bash
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/js16012/burst_lewam/logs/%x_%j.out
# Dec 9: METHOD=dinowm (E=pusht) or METHOD=pldm (E=fourroom|ant): training with stable-worldmodel 0.1.1, then our tasks.
source /scratch/js16012/burst_lewam/jobs/sw_body.sh
