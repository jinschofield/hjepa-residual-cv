#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2d32p
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --job-name=burst_setup
#SBATCH --output=/scratch/js16012/burst_reacher/logs/%x_%j.out
# 4 Dec: one-time setup on NYU Cloud Bursting, CPU only. Each stage leaves a marker, so a resubmit continues where it stopped.
#   1 Python 3.11 environment   2 code   3 Reacher data from Hugging Face   4 train/val split   5 CPU training smoke test   6 environment check
source /scratch/js16012/burst_reacher/jobs/common.sh; M=$K/markers; mkdir -p $M $S/bin; cd $S
stage "node: $(cat /proc/sys/kernel/hostname), $(nproc) cpus, $(free -g | awk '/Mem/{print $2}') GB"; df -h $S | tail -1

stage "1 environment"
if [ ! -f $M/env ]; then
  [ -x $S/bin/uv ] || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$S/bin UV_NO_MODIFY_PATH=1 sh || { echo "SETUP_FAIL uv install"; exit 1; }; }
  uv venv --python 3.11 $S/envs/hjepa || { echo "SETUP_FAIL venv"; exit 1; }
  uv pip install --python $P -r $K/requirements_burst.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match 2>&1 | tail -15 || true
  $P -c "import torch, lightning, mujoco, dm_control, h5py, hdf5plugin, hydra; print('torch', torch.__version__, 'mujoco', mujoco.__version__)" || { echo "SETUP_FAIL imports"; exit 1; }
  touch $M/env
fi
$P --version

stage "2 code"
if [ ! -f $M/code ]; then
  tar xzf $K/code_dec4.tar.gz -C $S || { echo "SETUP_FAIL untar"; exit 1; }
  uv pip install --python $P --no-deps -e $R 2>&1 | tail -3
  mkdir -p $R/logs $HJEPA_HOME/eval_trajs/reacher; cp $K/eval_trajs/reacher/goal_offset_25_val.pt $HJEPA_HOME/eval_trajs/reacher/
  [ -e $R/h_jepa/assets/eval_trajs ] || { mkdir -p $R/h_jepa/assets; ln -s $HJEPA_HOME/eval_trajs $R/h_jepa/assets/eval_trajs; }
  $P -c "import stable_worldmodel, gymnasium as gym; print('swm ok')" || { echo "SETUP_FAIL swm import"; exit 1; }
  touch $M/code
fi
ls $R/h_jepa/assets/eval_trajs/reacher

stage "3 Reacher data (23 GB archive, 93 GB unpacked; both removed after the split)"
RAW=$HJEPA_HOME/reacher_raw; mkdir -p $RAW
if [ ! -f $HJEPA_HOME/reacher_train.h5 ] || [ ! -f $HJEPA_HOME/reacher_val.h5 ]; then
  if [ ! -f $RAW/.unpacked ]; then
    [ -f $RAW/reacher.tar.zst ] || $S/envs/hjepa/bin/hf download quentinll/lewm-reacher --repo-type dataset --local-dir $RAW || { echo "SETUP_FAIL download"; exit 1; }
    command -v unzstd >/dev/null || uv pip install --python $P zstandard 2>&1 | tail -1
    if command -v unzstd >/dev/null; then tar -I "unzstd -T16" -xf $RAW/reacher.tar.zst -C $RAW
    else $P -c "
import zstandard, tarfile, sys
with open('$RAW/reacher.tar.zst','rb') as f:
    with zstandard.ZstdDecompressor().stream_reader(f) as r:
        with tarfile.open(fileobj=r, mode='r|') as t: t.extractall('$RAW')
"; fi || { echo "SETUP_FAIL unpack"; exit 1; }
    touch $RAW/.unpacked
  fi
  F=$(find $RAW -name "reacher.h5" | head -1); [ -n "$F" ] || { echo "SETUP_FAIL no reacher.h5"; find $RAW | head; exit 1; }
  [ "$F" = "$RAW/reacher.h5" ] || mv "$F" $RAW/reacher.h5
  stage "4 split: first 9,800 episodes train, last 200 val (the same split as on Torch)"
  cd $R/h_jepa; PYTHONPATH=$R:$R/h_jepa $P $K/jobs/reacher_prep.py 2>&1 | grep -v -i "warn\|deprecat" | tail -12 | cut -c1-300
  [ -f $HJEPA_HOME/reacher_train.h5 ] && [ -f $HJEPA_HOME/reacher_val.h5 ] || { echo "SETUP_FAIL split"; exit 1; }
  $P -c "
import h5py
for n,e in (('reacher_train',9800),('reacher_val',200)):
    with h5py.File('$HJEPA_HOME/'+n+'.h5','r') as f: print(n, 'episodes', len(f['ep_len']), 'steps', f['action'].shape[0]); assert len(f['ep_len'])==e
" && rm -f $RAW/reacher.h5 $RAW/reacher.tar.zst && echo "raw files removed"
fi
ls -la --block-size=G $HJEPA_HOME/reacher_*.h5

stage "5 training smoke test on CPU (6 batches)"
cd $R/h_jepa; rm -rf $HJEPA_HOME/ckpts/reacher/smoke_reacher
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 timeout 2400 $P main_hjepa.py --config-name reacher_hjepa_l2 output_model_name=smoke_reacher seed=42 quick_debug=true planning_eval.enabled=false final_probing_decoding_eval.enabled=false \
  trainer.accelerator=cpu trainer.precision=32 trainer.max_epochs=1 +trainer.limit_train_batches=6 +trainer.limit_val_batches=2 num_workers=4 loader.batch_size=16 loader.prefetch_factor=2 resume_every_n_steps=0 2>&1 \
  | grep -v -i "warn\|deprecat" | grep -E "rror|Trace|Exception|loss|Epoch|param|saved|episodes|File \"" | tail -15 | cut -c1-300
[ ${PIPESTATUS[0]} -eq 0 ] && echo "SMOKE_OK" || echo "SMOKE_FAIL"

stage "6 environment check with software rendering (render against recorded frames, replay, termination)"
export PYTHONPATH=$R:$R/h_jepa
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=$K/shims/osmesa_shim:$K/shims/libgl_shim:$LD_LIBRARY_PATH $P $K/jobs/reacher_prep.py --env 2>&1 | grep -E "RENDER|REPLAY|TERMINATES|Error" | cut -c1-300
stage "setup finished"; du -sh $S/envs $HJEPA_HOME 2>/dev/null
