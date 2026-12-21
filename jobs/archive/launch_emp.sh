#!/bin/bash
# Nov 25: raise informed empowerment. Empowerment term on imagined transitions (inverse model recovers the macro-action from the state and
# the PREDICTED next state, weight 50 as in the authors' inverse-dynamics recipe), without and with predict-the-change. Uniform lengths, held two.
L=/scratch/js16012/tmp/reach/launch_l2_arm.sh; U="--mode random --d_min 1 --d_max 3 --hist 1:0.34;2:0.33;3:0.33"
for env in ant fourroom cube pusht; do pre=$([ $env = ant ] && echo "" || echo ${env}_); for ts in 42 43 44; do
  NICE=0 bash $L $env ${pre}l2o_rand_uni_emp "$U --emp_coeff 50" $ts 6
  NICE=0 bash $L $env ${pre}l2o_fact_uni_resid_emp "$U --factored_lambda 0 --factored_mode resid --emp_coeff 50" $ts 6
done; done
