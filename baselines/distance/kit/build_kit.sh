#!/bin/bash
# Dec 11. Assemble the Cloud Bursting kit from /scratch/js16012/baselines/distance into /scratch/js16012/burst_kit/dist_ship:
#   burst_dist.tar.gz      code + jobs + patch + manifest (unpacks to /scratch/js16012/burst_dist)
#   burst_dist_data.tar    plain models (objects + twins + normalizers) and the small level-1 caches, laid out as data/H/... (installed
#                          only where missing; ~0.5 GB, uncompressed tar)
# The 3 GB AntMaze l1_train.pt is NOT in either; PASTE block 2b copies it only if the check reports it missing.
set -e
SRC=/scratch/js16012/baselines/distance; OUT=/scratch/js16012/burst_kit/dist_ship; ST=$OUT/stage; H=/scratch/js16012/hjepa_home
rm -rf $ST; mkdir -p $ST/burst_dist/{code/tests,jobs,patch} $ST/data_root/burst_dist/data/H
cp $SRC/{heads.py,build_cache.py,train_heads.py,ledger.py} $ST/burst_dist/code/; cp $SRC/tests/test_heads.py $ST/burst_dist/code/tests/
cp $SRC/patch/apply_distcost.py $SRC/patch/distcost_vs_torch_*.diff $ST/burst_dist/patch/
cp $SRC/kit/jobs/* $ST/burst_dist/jobs/; cp $SRC/kit/MANIFEST_torch_md5.txt $ST/burst_dist/; cp $SRC/DESIGN.md $ST/burst_dist/ 2>/dev/null || true
for f in ckpts/ant/l2o_fixed2/seed42/{l2o_fixed2_object.ckpt,normalizer.pt,config.yaml} ckpts/ant/l2o_fixed2_fd2/seed42/{l2o_fixed2_fd2_object.ckpt,normalizer.pt,config.yaml} \
         ckpts/fourroom/fourroom_l2o_fixed2/seed42/{fourroom_l2o_fixed2_object.ckpt,normalizer.pt,config.yaml} \
         ckpts/fourroom/fourroom_l2o_fixed2_fd2/seed42/{fourroom_l2o_fixed2_fd2_object.ckpt,normalizer.pt,config.yaml} \
         ckpts/ant/l2o_fixed2_ts43/seed42/{l2o_fixed2_ts43_object.ckpt,normalizer.pt,config.yaml} ckpts/ant/l2o_fixed2_ts43_fd2/seed42/{l2o_fixed2_ts43_fd2_object.ckpt,normalizer.pt,config.yaml} \
         ckpts/ant/l2o_fixed2_ts44/seed42/{l2o_fixed2_ts44_object.ckpt,normalizer.pt,config.yaml} ckpts/ant/l2o_fixed2_ts44_fd2/seed42/{l2o_fixed2_ts44_fd2_object.ckpt,normalizer.pt,config.yaml} \
         l3cache/l1_val.pt l3cache/fourroom_l1_train.pt l3cache/fourroom_l1_val.pt; do
  mkdir -p $ST/data_root/burst_dist/data/H/$(dirname $f); ln $H/$f $ST/data_root/burst_dist/data/H/$f 2>/dev/null || cp $H/$f $ST/data_root/burst_dist/data/H/$f; done
( cd $ST && find burst_dist -type f | sort | xargs md5sum > burst_dist/CODE_MD5.txt )
( cd $ST && tar czf $OUT/burst_dist.tar.gz burst_dist ); ( cd $ST/data_root && tar chf $OUT/burst_dist_data.tar burst_dist )
( cd $OUT && md5sum burst_dist.tar.gz > burst_dist.tar.gz.md5 && md5sum burst_dist_data.tar > burst_dist_data.tar.md5 )
rm -rf $ST; cat $OUT/*.md5; ls -la $OUT
