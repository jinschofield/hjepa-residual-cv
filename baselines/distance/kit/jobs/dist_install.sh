#!/bin/bash
# Dec 11 (distance kit). Run once on Bursting after unpacking. Copies the shipped input files into place ONLY where none exists (never overwrites),
# then checks every input against Torch's md5. Does NOT patch hierarchical_solver.py (separate PASTE block).
source /scratch/js16012/burst_dist/jobs/dist_common.sh || exit 9
if [ -d $KD/data ]; then ( cd $KD/data && find . -type f | while read f; do r=${f#./}; case $r in H/*) d=$H/${r#H/};; R/*) d=$R/${r#R/};; *) continue;; esac
  mkdir -p $(dirname $d); [ -f $d ] && echo "present (not touched): $d" || { cp $f $d && echo "installed $d"; }; done ); fi
echo "--- md5 against Torch (OK / MISSING / DIFFERENT)"; md5check; r=$?
patched && echo "hook: PRESENT in $R/h_jepa/hierarchical_solver.py" || echo "hook: not applied yet (PASTE block 'patch')"
[ $r = 0 ] && echo "INSTALL CHECK PASS" || echo "INSTALL CHECK: some inputs are MISSING or DIFFERENT (see above). AntMaze l1_train.pt missing -> PASTE block 2b."
