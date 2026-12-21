#!/bin/bash
# Dec 9. Run once on Bursting after unpacking (copies and checksums only; never overwrites an existing file):
#   bash /scratch/js16012/burst_hier/jobs/hier_install.sh
# 1. Torch's Push-T seed-42 residual lower level (pusht_lewm_resid, Dec 2: 10 epochs, batch 128) -> $H/ckpts/pusht/pusht_lewm_resid/seed42.
# 2. If $KH/stage holds the unpacked data tars (burst_hier_base.tar, burst_hier_pusht.tar): copies them into $H file by file:
#    the plain-lower-level baseline twins for the far-goal seeds 43 44 (AntMaze, FourRoom), the far task files, Push-T's goal-75 task file and
#    Push-T's seed-42 level-1 cache; then checks every copied file against Torch's md5 (base_md5.txt, pusht_md5.txt).
# 3. If h_jepa/assets/eval_trajs is a real folder (not the link to $H/eval_trajs), links the env folders it lacks.
source /scratch/js16012/burst_hier/jobs/hier_common.sh; D=$H/ckpts/pusht/pusht_lewm_resid/seed42; mkdir -p $D
if [ -f $D/pusht_lewm_resid_object.ckpt ]; then echo "present: $D (not touched)"; else cp -n $KH/pusht_lower42/{pusht_lewm_resid_object.ckpt,config.yaml,normalizer.pt,DONE} $D/ && echo "installed $D"; fi
( cd $D && md5sum -c $KH/pusht_lower42/MD5 2>&1 | grep -v ": OK$"; echo "Push-T seed-42 lower level checked (no lines above = equal to Torch's)" )
for L in base_md5.txt pusht_md5.txt; do [ -f $KH/$L ] || continue; n=0; m=0
  while read sum rel; do src=$KH/stage/hjepa_home/$rel; dst=$H/$rel; [ -f $dst ] || { [ -f $src ] && mkdir -p $(dirname $dst) && cp -n $src $dst && n=$((n+1)); }
    [ -f $dst ] || { echo "MISSING $rel (unpack the data tar into $KH/stage)"; continue; }
    [ "$(md5sum < $dst | cut -d' ' -f1)" = "$sum" ] && m=$((m+1)) || echo "DIFFERS from Torch: $dst"; done < $KH/$L
  echo "$L: $n copied, $m equal to Torch's"
  # companions of the twin objects (config, normalizer, DONE) are not checksummed
  for f in $(find $KH/stage/hjepa_home/ckpts -type f 2>/dev/null); do rel=${f#$KH/stage/hjepa_home/}; [ -f $H/$rel ] || { mkdir -p $(dirname $H/$rel); cp -n $f $H/$rel; }; done
done
A=$R/h_jepa/assets/eval_trajs
if [ -L $A ]; then echo "task folder $A is a link to $(readlink $A)"
else for d in fourroom fourroom_far ant pusht ogbench; do [ -e $A/$d ] || { ln -s $H/eval_trajs/$d $A/$d && echo "linked $A/$d"; }; done; fi
echo "Push-T path: $(pathmode pusht)"
