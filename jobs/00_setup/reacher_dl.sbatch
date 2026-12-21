#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:30:00
#SBATCH --job-name=reacher_dl
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 3: LeWM's Reacher data (DeepMind Control reacher, 10,000 episodes x 200 steps, 224 px; MIT) and its released checkpoint. Download, unpack, print the layout.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp HF_HOME=/scratch/js16012/tmp/hf_home HF_HUB_DISABLE_TELEMETRY=1
B=/scratch/js16012/envs/hjepa/bin; R=$HJEPA_HOME/reacher_raw; mkdir -p $R $HJEPA_HOME/ckpts/reacher/lewm_release; cd $R
[ -f reacher.tar.zst ] || $B/hf download quentinll/lewm-reacher --repo-type dataset --local-dir $R || { echo "DL_FAIL dataset"; exit 1; }
$B/hf download quentinll/lewm-reacher --local-dir $HJEPA_HOME/ckpts/reacher/lewm_release || echo "DL_FAIL checkpoint"
ls -la $R $HJEPA_HOME/ckpts/reacher/lewm_release
tar -I unzstd -tvf reacher.tar.zst | head -20
[ -f .unpacked ] || { tar -I "unzstd -T8" -xf reacher.tar.zst -C $R && touch .unpacked; }
find $R -name "*.h5" -o -name "*.hdf5" | head; du -sh $R
$B/python - <<'P'
import h5py, glob
for f in glob.glob('/scratch/js16012/hjepa_home/reacher_raw/**/*.h5', recursive=True)+glob.glob('/scratch/js16012/hjepa_home/reacher_raw/**/*.hdf5', recursive=True):
    with h5py.File(f,'r') as h:
        print(f); [print('  ',k,h[k].shape,h[k].dtype,h[k].compression) for k in h.keys()]
        for k in ('ep_len','ep_offset','step_idx','ep_idx','episode_idx'):
            if k in h: print('  ',k,'first',h[k][:5],'n',len(h[k]))
P
echo "reacher_dl done"
