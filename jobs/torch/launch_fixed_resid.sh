#!/bin/bash
# Nov 25: predict-the-change (skip only) under the FIXED stride of two, three training seeds, four environments.
L=/scratch/js16012/tmp/reach/launch_l2_arm.sh
for env in pusht cube ant fourroom; do pre=$([ $env = ant ] && echo "" || echo ${env}_); for ts in 42 43 44; do NICE=0 bash $L $env ${pre}l2o_fact_fixed2_resid "--mode fixed --stride 2 --factored_lambda 0 --factored_mode resid" $ts 6; done; done
