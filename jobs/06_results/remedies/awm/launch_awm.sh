#!/bin/bash
# Dec 22: submit the AWM fine-tunes (2 GPU jobs: three and two processes) and one packed evaluation job per environment (afterok).
# Scales from the paper's task families (its Table 4), fixed in SPEC.md: navigation 0.20 / 0.08, manipulation 0.05 / 0.02.
W=/scratch/js16012/tmp/bl22/awm; B=/scratch/js16012/tmp/bypass; H=/scratch/js16012/hjepa_home
for E in ant fourroom pusht cube scene; do P=${E}_; [ $E = ant ] && P=""; [ -e $H/ckpts/$E/${P}l2o_fixed2_awm ] && { echo "STALE $E"; exit 1; }; done
JA=$(sbatch --parsable --job-name=b22_awm_train_a --export=ALL,SPECS="ant:0.20:0.08 fourroom:0.20:0.08 pusht:0.05:0.02" $W/pack_train_awm.sbatch) || exit 1
JB=$(sbatch --parsable --job-name=b22_awm_train_b --export=ALL,SPECS="cube:0.05:0.02 scene:0.05:0.02" $W/pack_train_awm.sbatch) || exit 1
echo "train_a (ant fourroom pusht) $JA $(date +%H:%M)" | tee -a $W/jobs.txt; echo "train_b (cube scene) $JB $(date +%H:%M)" | tee -a $W/jobs.txt
for E in ant fourroom pusht cube scene; do P=${E}_; [ $E = ant ] && P=""; n=${P}l2o_fixed2_awm; J=$JA; case $E in cube|scene) J=$JB;; esac
  V=$(sbatch --parsable --time=03:59:00 --dependency=afterok:$J --job-name=b22_awm_eval_$E --export=ALL,ENV=$E,FULL=$n,HELD=2,EVALCFG=${E}_l2_seg $B/pack_eval.sbatch)
  echo "eval $E $n $V after $J -> $H/results/${n}_fd2/${E}_l2_seg/p4{2,3,4}/metrics.yaml" | tee -a $W/jobs.txt; done
