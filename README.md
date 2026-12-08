# Residual predictor for planning in visual world models (CSCI-GA 2271, Agent track)

## What do I study?

I study a hierarchical JEPA world model that learns from pixels and plans by gradient search over latent actions.
I test it in visual environments: AntMaze, FourRoom, Push-T, Cube, Scene and Reacher.
The problem I study is wishful thinking.
The plain predictor rebuilds the whole next state from the state and the latent action.
The planner then finds latent actions far from the data that the model imagines as large, good moves.

## What is the fix?

I add a copy of the state to the predictor's output.
The residual predictor computes next state = state + predictor(state, latent action).
The network, the loss and the data stay the same.

## Why does it work?

My account is that plain re-synthesis erases a small change to an imagined state.
The search's gradient is that same small change read backwards, so it fades too.
The residual copies the state, so the change and its gradient both survive the step.

## How do I test the account causally?

I run four tests at planning time.
- Block the gradient route: the residual keeps its values, but the gradient cannot use the copy.
- Erase the kept changes: each imagined state is reset to its nearest real state.
- Add the route to plain: plain keeps its values and gains the copy's gradient route.
- Bound the latent actions: plain may only search close to the training latent actions.

## Where does the method live?

- Residual predictor: `h_jepa/models/jepa.py`, `JEPA.configure_factored` and `JEPA.factored_combine` (mode `resid`).
- Top-level training: `h_jepa/train_l3.py` with `--factored_lambda 0 --factored_mode resid`.
- Residual lower level: the overrides `+level1.factored.mode=resid +level1.factored.lam=0` (see `jobs/bursting/lower/common.sh`).
- Block, erase, carry and add: `h_jepa/models/jepa.py`, variables `ZSNAP` and `ZSNAP_MODE` (`idcut`, `erase`, `carry`, `idadd`).
- Pool of real states for erase: `h_jepa/dump_manpool.py`.
- Bound on latent actions: `action_clip_sigma` in `stable_worldmodel/solver/gd.py`.

## How do I train and evaluate?

I train the top level on the cached stream of a frozen lower level, as in `jobs/bursting/ndi/b_ndi.sbatch`:

    cd h_jepa
    python train_l3.py --name <name> --seed 42 --mode random --d_min 1 --d_max 3 --hist "1:0.34;2:0.33;3:0.33" \
      --level 2 --config ant_hjepa_l2_seg --pretrained <lower-level ckpt> --cache <train cache> --val_cache <val cache> \
      --out_root <ckpt dir> --factored_lambda 0 --factored_mode resid
    python make_forced_dur.py <name> <name>_fd2 2

I evaluate on CPU nodes, as in `jobs/torch/cpu_eval_wp.sbatch`:

    python eval.py --config-name fourroom_l2_seg policy=<twin ckpt> seed=42 output.dir=<out dir>

I train and evaluate the lower level alone with `jobs/bursting/lower/b_lower.sbatch` and `b_lower_eval.sbatch`.

## Which script makes each result?

- Tasks solved, plain against residual: `jobs/torch/pack_eval*.sbatch` and `jobs/torch/cpu_eval*.sbatch`.
- Share of a small change kept after one step: `h_jepa/diag_why.py`, `jobs/torch/why.sbatch`, `jobs/torch/why_table_dec6.py`.
- Imagined move for a scaled latent action: `h_jepa/diag_anchor.py` and `h_jepa/diag_anchor_curve.py`.
- Block, erase and add: `jobs/torch/launch_erase_envs.sh` through `jobs/torch/cpu_eval_wp.sbatch`, table `jobs/torch/zsnap_table_dec6.py`.
- Bound on latent actions: `jobs/torch/launch_clip.sh`, table `jobs/torch/clip_table.py`.
- I filed each prediction before its run: `jobs/torch/*_prediction_*.md`.

## Things I am waiting on

- The block test in AntMaze, which needs a GPU.
- The mechanism tests in Reacher.
- The residual lower levels on Cloud Bursting.
- The erase test on plain outside FourRoom.

## What does this project share with my DL project?

The two projects share the code base; this project's contribution is the residual predictor and its causal tests.

## History and credit

The base is the authors' H-JEPA code, https://github.com/kevinghst/H-JEPA (MIT licence).
Their README is kept as `README_HJEPA.md`, and their commits come first in the history.
My commits up to the 10 November snapshot follow with their original dates.
I committed the later work on 8 December, and each message names the dates of that work.
No commit date is changed.

## Agent track

This project is on the Agent track.
I used Claude Code for code, experiments and analysis.
An Agent Log accompanies the final report.
It says what the tool did, where it failed, and how I verified the results.
