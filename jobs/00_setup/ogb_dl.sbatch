#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: download the official OGBench image datasets for the two new environments (HumanoidMaze medium: stitch and navigate; Scene: play), about 16 GB.
cd /scratch/js16012/hjepa_home/ogbench_raw; D=https://rail.eecs.berkeley.edu/datasets/ogbench
for n in visual-scene-play-v0-val visual-scene-play-v0 visual-humanoidmaze-medium-stitch-v0-val visual-humanoidmaze-medium-navigate-v0-val visual-humanoidmaze-medium-stitch-v0 visual-humanoidmaze-medium-navigate-v0; do
  [ -f $n.npz ] && { echo "have $n"; continue; }
  wget -q -c -O $n.npz.part $D/$n.npz && mv $n.npz.part $n.npz && echo "ok $n $(du -h $n.npz | cut -f1)" || echo "FAIL $n"
done
/scratch/js16012/envs/hjepa/bin/python - <<'P'
import numpy as np, glob
for f in sorted(glob.glob('*-val.npz')):
    d=np.load(f); print(f, {k:(d[k].shape,str(d[k].dtype)) for k in d.files})
P
ls -la; echo "ogb_dl done"
