"""LeWAM's own trainer (scripts/train_lewam.py, unchanged) on our training files, with two in-memory changes.

1. lewam_ours: frames under 224 pixels are upsampled to 224 before their encoder (Scene, AntMaze only).
2. Validation batches per epoch are capped at LEWAM_VAL_STEPS (default 200) instead of train.steps_per_epoch.
   Validation only picks the checkpoint with the lowest validation action loss (their rule); it never trains.
   Without the cap, a capped epoch would spend as long validating as training (data loading dominates).

Everything else is theirs: configs/train/gr.yaml (batch 128, lr 1.5e-4, AdamW wd 1e-4, 50 epochs with 5 warmup,
cosine per epoch, fp32, clip 1, seed 42, SIGReg 0.04, 90/10 split of start points inside the TRAINING file), the
model, the loss and the resume logic (run_dir/lewam_full.pt after every epoch).

Run (config path must be given, the script is loaded as a module):
  python train_lewam_ours.py -cp /scratch/js16012/baselines/lewam/configs/train --config-name gr \
      dataset_path=<our *_train.h5> run_name=<name> data.source=h5 data.load_in_ram=false data.img_size=<224|64> ...
"""
import importlib.util
import os
import sys
from pathlib import Path

LEWAM = Path(os.environ.get("LEWAM_REPO", "/scratch/js16012/baselines/lewam"))
PORT = Path(__file__).resolve().parent
sys.path[:0] = [str(LEWAM), str(PORT)]

import lewam_ours  # noqa: E402,F401  (side effect: the 64-pixel upsampling)

spec = importlib.util.spec_from_file_location("train_lewam", LEWAM / "scripts" / "train_lewam.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["train_lewam"] = mod
spec.loader.exec_module(mod)

VAL_STEPS = int(os.environ.get("LEWAM_VAL_STEPS", "200"))
_make_loader = mod.make_loader
_calls = {"n": 0}


def make_loader(dataset, batch_size, steps_per_epoch, **kwargs):
    _calls["n"] += 1                       # their main() builds the train loader first, then the validation loader
    if _calls["n"] == 2 and VAL_STEPS > 0:
        steps_per_epoch = VAL_STEPS
    print(f"[ours] loader {_calls['n']} ({'train' if _calls['n'] == 1 else 'val'}): {len(dataset)} start points, "
          f"{steps_per_epoch or 'all'} batches of {batch_size} per epoch", flush=True)
    return _make_loader(dataset, batch_size, steps_per_epoch, **kwargs)


mod.make_loader = make_loader

if __name__ == "__main__":
    mod.main()
