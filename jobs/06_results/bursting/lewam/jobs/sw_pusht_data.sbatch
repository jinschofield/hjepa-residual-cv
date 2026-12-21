#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --job-name=sw_pusht_data
#SBATCH --output=/scratch/js16012/burst_lewam/logs/%x_%j.out
# Dec 9, Bursting CPU: decompresses the Push-T TRAINING file copied from Torch (pusht_expert_train.h5.zst, 13 GB) into
# $H/pusht_expert_train.h5 (46,326,087,680 bytes, same file as on Torch), then removes the .zst. Needed only for DINO-WM.
source /scratch/js16012/burst_lewam/jobs/common_lewam.sh; Z=$H/pusht_expert_train.h5.zst; O=$H/pusht_expert_train.h5; SECONDS=0
[ -f $O ] && [ "$(stat -c %s $O)" -eq 46326087680 ] && { echo "already there"; exit 0; }
[ -f $Z ] || { echo "missing $Z (copy it from Torch first)"; exit 4; }
if command -v zstd >/dev/null; then zstd -d --long=31 -T8 -f $Z -o $O.tmp
else $P -c "import zstandard,sys; d=zstandard.ZstdDecompressor(max_window_size=2**31); d.copy_stream(open(sys.argv[1],'rb'), open(sys.argv[2],'wb'), read_size=1<<24, write_size=1<<24)" $Z $O.tmp || { uv pip install --python $P zstandard && $P -c "import zstandard,sys; d=zstandard.ZstdDecompressor(max_window_size=2**31); d.copy_stream(open(sys.argv[1],'rb'), open(sys.argv[2],'wb'), read_size=1<<24, write_size=1<<24)" $Z $O.tmp; }; fi
[ "$(stat -c %s $O.tmp)" -eq 46326087680 ] && mv $O.tmp $O && rm -f $Z && echo "PUSHT_DATA_OK ${SECONDS}s" || { echo "size differs: $(stat -c %s $O.tmp)"; exit 5; }
