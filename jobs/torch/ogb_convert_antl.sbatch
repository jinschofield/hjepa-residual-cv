#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=110G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: OGBench image datasets to the H-JEPA h5 layout. HumanoidMaze train = stitch then navigate (2M transitions each); validation = stitch.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1
# Dec 6: AntMaze-large, same layout as medium: train = explore then stitch, validation = stitch.
R=$HJEPA_HOME/ogbench_raw; P=/scratch/js16012/envs/hjepa/bin/python; C=/scratch/js16012/tmp/bypass/ogb_convert.py; rc=0
[ -f $HJEPA_HOME/visual_antmaze_large_stitch_val.h5 ] || $P $C visual_antmaze_large_stitch_val maze $R/visual-antmaze-large-stitch-v0-val.npz || rc=1
[ -f $HJEPA_HOME/visual_antmaze_large_explore_stitch_train.h5 ] || $P $C visual_antmaze_large_explore_stitch_train maze $R/visual-antmaze-large-explore-v0.npz $R/visual-antmaze-large-stitch-v0.npz || rc=1
ls -la $HJEPA_HOME/visual_antmaze_large*; echo "convert rc=$rc"; exit $rc
