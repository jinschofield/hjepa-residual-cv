#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 3: CPU smoke test of training a 2-level H-JEPA on Reacher (a few steps, no evaluation), then the environment check with software rendering.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp HF_HOME=/scratch/js16012/hf_home WANDB_MODE=disabled PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8
cd /scratch/js16012/H-JEPA_official/h_jepa; rc=0
for spec in reacher:reacher_hjepa_l2; do env=${spec%:*}; cfg=${spec#*:}; rm -rf $HJEPA_HOME/ckpts/$env/smoke_$env; SECONDS=0; echo "== $cfg"
  timeout 2200 /scratch/js16012/envs/hjepa/bin/python main_hjepa.py --config-name $cfg output_model_name=smoke_$env seed=42 quick_debug=true planning_eval.enabled=false final_probing_decoding_eval.enabled=false \
    trainer.accelerator=cpu trainer.precision=32 trainer.max_epochs=1 +trainer.limit_train_batches=6 +trainer.limit_val_batches=2 num_workers=4 loader.batch_size=16 loader.prefetch_factor=2 resume_every_n_steps=0 2>&1 \
    | grep -v -i "warn\|deprecat" | grep -v "^\s*$" | grep -E "rror|Trace|Exception|loss|epoch|Epoch|step|shape|param|saved|dataset|transitions|episodes|File \"" | tail -22 | cut -c1-300
  r=${PIPESTATUS[0]}; echo "$cfg rc=$r in ${SECONDS}s"; [ $r -eq 0 ] && echo "SMOKE_OK $env" || { echo "SMOKE_FAIL $env"; rc=1; }
  ls $HJEPA_HOME/ckpts/$env/smoke_$env/seed42 2>/dev/null | head -5
done

export PYTHONPATH=/scratch/js16012/H-JEPA_official:/scratch/js16012/H-JEPA_official/h_jepa
for gl in osmesa egl; do echo "== env check with MUJOCO_GL=$gl"; MUJOCO_GL=$gl PYOPENGL_PLATFORM=$gl LD_LIBRARY_PATH=/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH /scratch/js16012/envs/hjepa/bin/python /scratch/js16012/tmp/bypass/reacher_prep.py --env > $TMPDIR/reacher_env_$gl.txt 2>&1; r=$?; grep -E "RENDER|REPLAY|TERMINATES|Error" $TMPDIR/reacher_env_$gl.txt | cut -c1-400; [ $r -eq 0 ] && { echo "ENV_OK $gl"; break; }; done
exit $rc
