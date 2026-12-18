# LeWAM baseline port: state on 8 Dec 2026

Nothing here trains a real model. H-JEPA_official is not modified. No GPU job was run.

## Source
- Paper: arXiv 2610.12818, "LeWAM: End-to-End World and Action Modeling with JEPAs" (Fu, Siebert, Halicki, Balestriero).
  Not the other LeWAM (arXiv 2610.12407). Text copy: `paper.txt` (from arxiv.org/html).
- Code: https://github.com/MinghaoFu/lewam cloned to `/scratch/js16012/baselines/lewam`,
  commit 85f014f2c7b503dedd2cb2cd195ce573b1c7737a (29 Nov 2026). Licence: MIT.
- Released: checkpoints and datasets on Hugging Face (LeWAM/lewam-<task>), configs copied to `hf_meta/`.

## Environment
- `/scratch/js16012/baselines/lewam_env` (uv, Python 3.11, torch cu128), built by `install_env.sh`.
- Deviation from their install: `egl_probe` is left out (does not build here; only robomimic needs it), and
  robomimic and DexMimicGen are not installed. Our environments do not use them.

## Files
- `install_env.sh`: builds the environment.
- `smoke_lewam.sbatch`, `smoke_extra.py`: the CPU smoke test (their trainer on our Push-T training file, forward pass,
  timed steps, timed planning, structure of our task file). Logs in `logs/`.
- `swm_home/`: STABLEWM_HOME for LeWAM runs (separate from /scratch/js16012/stablewm_home).

## Facts checked
- Our h5 files already have the columns LeWAM's trainer needs (`pixels` uint8 (N,H,W,3), `action`, `ep_offset`, `ep_len`).
- Push-T: LeWAM's pusht.h5 has 18,685 trajectories, 2,336,736 frames, 43.1 GiB. Ours (`pusht_expert_train.h5`) has the
  same counts and 43.14 GiB. The compressed archives have different hashes, so byte identity is not shown.
- Cube and Reacher: LeWAM trained on all 10,000 LeWM trajectories. Ours are split 9,800 train / 200 validation, and our
  tasks come from the 200. The released Cube and Reacher checkpoints have therefore seen our task episodes.
- Scene: LeWAM collected its own 224-pixel expert data. Ours is OGBench visual-scene-play at 64 pixels.
- The default encoder (`resnet18dp`) crops to 202 pixels in code, so 64-pixel data (Scene, AntMaze) needs a change.
- LeWAM's evaluation draws (episode, start) pairs from a dataset by seed. Ours loads 50 fixed tasks from a `.pt` file
  through our own copy of stable_worldmodel (`World.evaluate_from_dataset(load_eval_trajs_path=...)`).
  Both use the same policy interface (`get_action(info_dict)` with `pixels` and `goal`).

## Smoke test: job 26025400 (8 Dec, 4 CPU cores, 4 min 10 s, COMPLETED)
- A. Their trainer, unchanged, on our Push-T training file (`data.source=h5`, batch 8, 4 steps): rc 0, wrote
  `swm_home/checkpoints/smoke_pusht/` (lewam_best.pt, lewam_config.json). 15.96M parameters (paper: "about 16.9M").
- Action mean/std computed by their trainer from our file equal the released Push-T checkpoint's to 8 decimals:
  mean [-0.00781257, 0.00686069], std [0.20846748, 0.20674866]. So the Push-T training data is the same.
- Forward pass on 16 of our frames: latents (16, 192), finite.
- Reading the compressed h5: 12 ms per random frame, one process.
- Training step on CPU (4 threads): 1.78 s at batch 16 (64 images) = 27.8 ms per image.
- Planner import failed in the LeWAM environment: `libGL.so.1` missing (stable-worldmodel 0.1.1 imports a renderer).
  The adapter runs in the H-JEPA environment with our libGL shim instead.
- Our Push-T task file: 50 tasks, each 75 steps of pixels (3, 224, 224), action, proprio, state, episode_idx, step_idx.

## Adapter
- `eval_lewam_on_hjepa_tasks.py`: LeWAM's planner as the policy in our `planning_eval.run_planning_eval`
  (two functions replaced in memory, nothing in H-JEPA_official edited). Check job: `adapter_check.sbatch`.
- Check job 26028894 (8 Dec, 4 CPU cores): untrained smoke checkpoint, 2 of our Push-T tasks, budget 40. rc 0, both
  chunk files and metrics.yaml written through our harness. Success 0/2 (expected: the model saw 4 training steps).
  Evaluation time 1,171 s for 2 tasks x 40 steps = about 73 s per replan (5 actions) on 4 CPU cores.
  Note: `seeds` is null in metrics.yaml (our harness only fills it when the task file carries seeds).

## 9 Dec 2026: Bursting bundle (burst_kit/burst_lewam.tar.gz)
- Job scripts: `/scratch/js16012/burst_lewam/jobs` (common_lewam.sh, lw_body.sh, lw_train.sbatch, lw_eval.sbatch,
  lw_chain.sh, lw_check.sh, lw_status.sh); instructions in `/scratch/js16012/burst_lewam/README_FIRST.txt`.
- Training runs in the H-JEPA interpreter (envs/hjepa), not lewam_env: the Bursting copy of envs/hjepa already has
  torch, h5py, hdf5plugin, hydra and timm, so no new environment is shipped.
- `train_lewam_ours.py`: their scripts/train_lewam.py loaded as a module and run unchanged, with the validation loader
  capped at LEWAM_VAL_STEPS=200 batches. Recipe gr.yaml; epoch length train.steps_per_epoch=2000 (100k steps total).
- `lewam_ours.py`: frames under 224 px (Scene, AntMaze: 64 px) are upsampled bilinearly to 224 before their
  ResNet18 (which crops 202 px in code). Imported by the trainer wrapper and by the adapter.
- `check_splits.py`: training-file fingerprints and task-action search; Torch reference `split_hashes_torch.json`
  (job 26149497): 0/50 tasks found in the training file for all six environments; Push-T, Cube, Reacher and Scene
  tasks are all found in their validation files; FourRoom and AntMaze tasks are not dataset episodes (generated).
- Released Push-T checkpoint: `swm_home/checkpoints/lewam-pusht` (HF revision d8e7039, lewam_best.pt sha256 e649a703...).
- Smoke: burst_lewam/torch_smoke (jobs 26149498, 26150454).
