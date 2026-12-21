#!/bin/bash
# After the joint level-1 caches exist, run the information measures on the jointly trained two-level models.
H=/scratch/js16012/hjepa_home; T=/scratch/js16012/tmp/bypass
until [ "$(squeue -u js16012 -h -o '%j' | grep -c '^jointprec_')" = 0 ]; do sleep 60; done
: > $T/info_joint.tsv
for spec in "pusht|pusht_seg_fixed2" "pusht|pusht_seg_rand_uni" "pusht|pusht_seg_rand_short" "pusht|pusht_seg_rand_long" "ant|seg12_rand_short" "ant|plain_fixed2"; do e=${spec%%|*}; a=${spec##*|}; c=$H/l3cache/joint_${a}_l1_val.pt; ck=$H/ckpts/$e/$a/seed42/${a}_object.ckpt; [ -f $c ] && printf "%s\t%s\t%s\t2\t2\tjoint__%s\n" $e $ck $c $a >> $T/info_joint.tsv; done
cd /scratch/js16012/tmp && sbatch --parsable --job-name=info_joint --export=ALL,INV=$T/info_joint.tsv,SHARD=0,NSH=1 bypass/info_cpu.sbatch
