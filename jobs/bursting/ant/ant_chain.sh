#!/bin/bash
# Dec 6. Run ON THE NODE:  ssh NODE 'bash /scratch/js16012/burst_reacher/jobs/ant_chain.sh'      (ACCT=... to use another course account)
# Submits at once: AntMaze success with the position term (and a matched plain run), AntMaze far goals, and the FourRoom
# lower levels (ordinary and residual, 4 epochs, each then evaluated alone).
export PATH=/opt/slurm/bin:$PATH; J=/scratch/js16012/burst_reacher/jobs; mkdir -p /scratch/js16012/H-JEPA_official/logs
A=${ACCT:-csci_ga_2271-2026fa}; s() { sbatch --parsable -A $A "$@"; }
echo "account $A"
echo "AntMaze plain, matched run:   $(s --job-name=bant_plain --export=ALL,FULL=l2o_fixed2_fd2,EVALCFG=ant_l2_seg,TAG=burst $J/b_ant_eval.sbatch)"
echo "AntMaze plain + position:     $(s --job-name=bant_pc --export=ALL,FULL=l2o_fixed2_fd2,EVALCFG=ant_l2_seg,TAG=pc1,POSCOST_W=1,BASEARM=l2o_fixed2 $J/b_ant_eval.sbatch)"
echo "AntMaze 5 cells, length loss: $(s --job-name=bant_d5_len --export=ALL,FULL=l2o_rand_uni_fd2,EVALCFG=ant_l2_seg_d5,TAG=burst $J/b_ant_eval.sbatch)"
for m in l2o_fixed2_fd2 l2o_rand_uni_fd2 l2o_fact_uni_resid_fd2; do echo "AntMaze 7 cells, $m: $(s --job-name=bant_d7 --export=ALL,FULL=$m,EVALCFG=ant_l2_seg_d7,TAG=burst $J/b_ant_eval.sbatch)"; done
echo "FourRoom lower level, ordinary: $(s --job-name=tr_fourroom_lewm --export=ALL,ENVDIR=fourroom,CONFIG=fourroom_lewm,NAME=fourroom_lewm,FLATCFG=fourroom_flat $J/b_lewm_env.sbatch)"
echo "FourRoom lower level, residual: $(s --job-name=tr_fourroom_lewm_resid --export=ALL,ENVDIR=fourroom,CONFIG=fourroom_lewm,NAME=fourroom_lewm_resid,FLATCFG=fourroom_flat,EXTRA="+level1.factored.mode=resid +level1.factored.lam=0" $J/b_lewm_env.sbatch)"
squeue -u $USER -o "%.9i %.26j %.3t %.10M %R"
