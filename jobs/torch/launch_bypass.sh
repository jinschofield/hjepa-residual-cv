#!/bin/bash
# Nov 25: bypass replication, decomposition controls and the two-by-two with the inverse-dynamics term, level 2 on the frozen
# authors' level 1, uniform lengths one to three, held two, three training seeds by three planner seeds.
L=/scratch/js16012/tmp/reach/launch_l2_arm.sh; U="--mode random --d_min 1 --d_max 3 --hist 1:0.34;2:0.33;3:0.33"; IDM="--idm_coeff 50 --action_sigreg_coeff 0.005"
run(){ env=$1; name=$2; extra=$3; shift 3; pre=$([ $env = ant ] && echo "" || echo ${env}_); for ts in "$@"; do NICE=$NICE bash $L $env ${pre}l2o_$name "$U $extra" $ts 6; done; }
for env in pusht cube; do export NICE=0
  run $env fact_uni_lam0     "--factored_lambda 0" 43 44
  run $env fact_uni_resid    "--factored_lambda 0 --factored_mode resid" 42 43 44
  run $env fact_uni_delta    "--factored_lambda 0 --factored_mode delta" 42 43 44
  run $env fact_uni_noskip   "--factored_lambda 0 --factored_mode noskip" 42 43 44
  run $env rand_uni_idm      "$IDM" 42 43 44
  run $env fact_uni_lam0_idm "--factored_lambda 0 $IDM" 42 43 44
done
export NICE=200
run ant fact_uni_lam0 "--factored_lambda 0" 43 44
run fourroom fact_uni_lam0 "--factored_lambda 0" 42 43 44
for env in ant fourroom; do
  run $env fact_uni_resid "--factored_lambda 0 --factored_mode resid" 42 43 44
  run $env rand_uni_idm   "$IDM" 42 43 44
done
