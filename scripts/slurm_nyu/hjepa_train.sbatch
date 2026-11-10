#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds   # 44 GB L40S nodes OOM on the 3-level joint resume (seg3_fixed2 lost 10 chunks on 2026-10-11)
#SBATCH --gres=gpu:1
#SBATCH --job-name=hjepa_official_train
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=03:59:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Official H-JEPA training on NYU torch.  CONFIG=<config/train name>  NAME=<output_model_name>  OVERRIDES="k=v ..."
# Resumable: the run dir's lightning_resume/last.ckpt (written every 2000 steps) is picked up on every chunk.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl HF_HOME=/scratch/js16012/hf_home
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # variable-length segment batches fragment the caching allocator (Push-T 224px OOM after ~1000 steps)
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
cd /scratch/js16012/H-JEPA_official/h_jepa; SECONDS=0
DONE=$HJEPA_HOME/ckpts/${ENVDIR:-ant}/${NAME:?}/seed${SEED:-42}/DONE   # ENVDIR: ant (default) or pusht
if [ -f "$DONE" ]; then echo "already finished: $(cat $DONE)"; exit 0; fi
/scratch/js16012/envs/hjepa/bin/python main_hjepa.py --config-name ${CONFIG:?} output_model_name=${NAME} seed=${SEED:-42} planning_eval.enabled=false final_probing_decoding_eval.enabled=false ${OVERRIDES:-} 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | grep --line-buffered -v "^\s*$"
rc=${PIPESTATUS[0]}; echo "rc=$rc elapsed=${SECONDS}s"
[ $rc -eq 0 ] && ls $HJEPA_HOME/ckpts/${ENVDIR:-ant}/${NAME}/seed${SEED:-42}/*_object.ckpt >/dev/null 2>&1 && echo "$(date) rc=0" > $DONE
exit $rc
