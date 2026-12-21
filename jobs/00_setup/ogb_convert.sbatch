#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=110G
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: OGBench image datasets to the H-JEPA h5 layout. HumanoidMaze train = stitch then navigate (2M transitions each); validation = stitch.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
R=$HJEPA_HOME/ogbench_raw; P=/scratch/js16012/envs/hjepa/bin/python; C=/scratch/js16012/tmp/bypass/ogb_convert.py; rc=0
[ -f $HJEPA_HOME/visual_scene_play_val.h5 ] || $P $C visual_scene_play_val scene $R/visual-scene-play-v0-val.npz || rc=1
[ -f $HJEPA_HOME/visual_scene_play_train.h5 ] || $P $C visual_scene_play_train scene $R/visual-scene-play-v0.npz || rc=1
[ -f $HJEPA_HOME/visual_humanoidmaze_medium_stitch_val.h5 ] || $P $C visual_humanoidmaze_medium_stitch_val maze $R/visual-humanoidmaze-medium-stitch-v0-val.npz || rc=1
[ -f $HJEPA_HOME/visual_humanoidmaze_medium_stitch_navigate_train.h5 ] || $P $C visual_humanoidmaze_medium_stitch_navigate_train maze $R/visual-humanoidmaze-medium-stitch-v0.npz $R/visual-humanoidmaze-medium-navigate-v0.npz || rc=1
ls -la $HJEPA_HOME/visual_scene* $HJEPA_HOME/visual_humanoid*; echo "convert rc=$rc"; exit $rc
