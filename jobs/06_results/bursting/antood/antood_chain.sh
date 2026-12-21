#!/bin/bash
# Dec 8. Run ON THE NODE: ssh NODE 'bash /scratch/js16012/burst_antood/jobs/antood_chain.sh'   (DRY=1 prints without submitting; ACCT=... overrides the account)
# Submits up to 6 jobs: plain, all three and flat at 6 and 9 cells. Skips a job whose three results exist or whose name is already in the queue.
export PATH=/opt/slurm/bin:$PATH; H=/scratch/js16012/hjepa_home; J=/scratch/js16012/burst_antood/jobs; A=${ACCT:-csci_ga_2271-2026fa}; n=0
mkdir -p /scratch/js16012/H-JEPA_official/logs
for L in c6 c9; do for m in plain all3 flat; do
  case $m in plain) ex="MODE=arm,FULL=l2o_fixed2_fd2"; d=$H/results/l2o_fixed2_fd2/ant_l2_seg_${L}_burst;;
             all3)  ex="MODE=arm,FULL=l2o_fact_uni_resid_fd2"; d=$H/results/l2o_fact_uni_resid_fd2/ant_l2_seg_${L}_burst;;
             flat)  ex="MODE=flat"; d=$H/results/ant_hjepa_l2/ant_flat_${L}_burst;; esac
  name=ao_${m}_$L
  [ -f $d/p42/metrics.yaml ] && [ -f $d/p43/metrics.yaml ] && [ -f $d/p44/metrics.yaml ] && { echo "$name: done"; continue; }
  squeue -h -u $USER -o %j | grep -qx $name && { echo "$name: already in the queue"; continue; }
  if [ -n "${DRY:-}" ]; then echo "$name: would submit ($ex,LEVEL=$L)"; else echo "$name: $(sbatch --parsable -A $A --job-name=$name --export=ALL,$ex,LEVEL=$L $J/b_antood.sbatch)"; n=$((n+1)); fi
done; done
echo "submitted: $n job(s)"; squeue -u $USER -o "%.9i %.20j %.3t %.10M %R"
