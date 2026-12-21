#!/bin/bash
# Dec 6 late: the erase test (ZSNAP_MODE=erase) for Push-T, Cube and Scene, launched as the FourRoom runs were (snap_pool.pt of 8000 real states,
# tag erase, planner seed 42) with the sharding of the idcut runs of these environments (5 shards + a finish job).  Everything is niced so it
# yields to the start-noise jobs.  Chain per environment: pool -> smoke (1 task) -> check (the "wplog zsnap: mode erase" line must be in the smoke
# log) -> real runs.  usage: launch_erase_envs.sh ENV [ENV ...]
B=/scratch/js16012/tmp/bypass; H=/scratch/js16012/hjepa_home; L=/scratch/js16012/H-JEPA_official/logs
GL=HJEPA_MUJOCO_GL=osmesa,MUJOCO_GL=osmesa,PYOPENGL_PLATFORM=osmesa,LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim
for ENV in "$@"; do
  case $ENV in pusht) CFG=pusht_l2_seg; SEEDS=("" _ts43 _ts44);; cube) CFG=cube_l2_seg; SEEDS=("" _ts43 _ts44);; scene) CFG=scene_l2_seg_o80; SEEDS=("");; *) echo "unknown $ENV"; exit 1;; esac
  ARMS=""; for s in "${SEEDS[@]}"; do ARMS="$ARMS ${ENV}_l2o_fact_fixed2_resid$s ${ENV}_l2o_fixed2$s"; done
  P=$(ENVN=$ENV ARMS="$ARMS" MAN_NAME=snap_pool.pt MAN_NPOOL=8000 sbatch --parsable --nice=100 --export=ALL --job-name=snappool_$ENV $B/manpool.sbatch); echo "$ENV pool $P"
  for KIND in fact_fixed2_resid fixed2; do
    [ $KIND = fixed2 ] && N=400 || N=200
    F0=${ENV}_l2o_$KIND; Z=$H/ckpts/$ENV/$F0/seed42/snap_pool.pt
    S=$(sbatch --parsable --nice=$((N-50)) --dependency=afterok:$P --array=0 --time=00:20:00 --job-name=ce_${F0}_zsmoke_erase --export=ALL,ENV=$ENV,FULL=$F0,HELD=2,EVALCFG=$CFG,TAG=zsmoke_erase,SHARDS=50,OVERRIDES=,ZSNAP=$Z,ZSNAP_MODE=erase,$GL $B/cpu_eval_wp.sbatch)
    C=$(sbatch --parsable --nice=$((N-50)) --dependency=afterany:$S --account=torch_pr_236_cds --partition=cs,cpu_short --cpus-per-task=1 --mem=1G --time=00:05:00 --job-name=zchk_${F0} --output=$L/%x_%j.out --wrap="grep -h 'wplog zsnap: mode erase' $L/ce_${F0}_zsmoke_erase_${S}_0.out")
    echo "$F0 smoke $S check $C"
    for s in "${SEEDS[@]}"; do
      FULL=$F0$s; Z=$H/ckpts/$ENV/$FULL/seed42/snap_pool.pt; EX=ENV=$ENV,FULL=$FULL,HELD=2,EVALCFG=$CFG,TAG=erase,OVERRIDES=,ZSNAP=$Z,ZSNAP_MODE=erase,$GL
      A=$(sbatch --parsable --nice=$N --dependency=afterok:$C --array=0-4 --job-name=ce_${FULL}_erase --export=ALL,SHARDS=5,$EX $B/cpu_eval_wp.sbatch)
      F=$(sbatch --parsable --nice=$N --dependency=afterok:$C,afterany:$A --job-name=cf_${FULL}_erase --export=ALL,$EX $B/cpu_eval_wp.sbatch); echo "$FULL erase: array $A, finish $F"
    done
  done
done
