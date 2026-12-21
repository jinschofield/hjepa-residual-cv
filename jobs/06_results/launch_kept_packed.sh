#!/bin/bash
# Nov 25: the two sets the user asked to keep, resubmitted as packed jobs.
#  (1) predict the change under the FIXED stride of two, four environments, three training seeds;
#  (2) the composing models (uniform lengths, plain and predict-the-change) planned at a held length of three in Cube and FourRoom.
H=/scratch/js16012/hjepa_home; B=/scratch/js16012/tmp/bypass
for env in pusht cube ant fourroom; do case $env in ant) PRE=; CP=ant_; CACHE=l1;; *) PRE=${env}_; CP=${env}_; CACHE=${env}_l1;; esac
  base=${PRE}l2o_fact_fixed2_resid
  ARGS="--mode fixed --stride 2 --factored_lambda 0 --factored_mode resid --level 2 --config ${CP}hjepa_l2_seg --pretrained $H/ckpts/$env/${CP}hjepa_l2/seed42/${CP}hjepa_l2_object.ckpt --cache $H/l3cache/${CACHE}_train.pt --val_cache $H/l3cache/${CACHE}_val.pt --out_root $H/ckpts/$env"
  need=0; for ts in 42 43 44; do [ -f $H/ckpts/$env/$base$([ $ts = 42 ] || echo _ts$ts)/seed42/DONE ] || need=1; done
  DEP=""; if [ $need = 1 ]; then J=$(sbatch --parsable --job-name=pk_$base --export=ALL,ENVDIR=$env,BASE=$base,ARGS="$ARGS" $B/pack_train.sbatch); echo "packtrain $base $J"; DEP="--dependency=afterok:$J"; else echo "all three seeds trained: $base"; fi
  for ts in 42 43 44; do full=$base$([ $ts = 42 ] || echo _ts$ts); E=$(sbatch --parsable $DEP --job-name=pe_$full --export=ALL,ENV=$env,FULL=$full,HELD=2,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch); echo "packeval $full $E"; done
done
for env in cube fourroom; do for a in rand_uni fact_uni_resid; do for ts in 42 43 44; do full=${env}_l2o_$a$([ $ts = 42 ] || echo _ts$ts)
  E=$(sbatch --parsable --job-name=pe3_$full --export=ALL,ENV=$env,FULL=$full,HELD=3,EVALCFG=${env}_l2_seg $B/pack_eval.sbatch); echo "packeval3 $full $E"; done; done; done
