#!/bin/bash
# Dec 6. Run ON THE NODE: ssh NODE 'bash /scratch/js16012/burst_reacher/jobs/ndi_chain.sh'   (DL account by default; ACCT=... to override)
export PATH=/opt/slurm/bin:$PATH; J=/scratch/js16012/burst_reacher/jobs; mkdir -p /scratch/js16012/H-JEPA_official/logs
A=${ACCT:-ds_ga_1008_002-2026fa}
for t in 42 43 44; do echo "ndi seed $t: $(sbatch --parsable -A $A --job-name=bndi_$t --export=ALL,TSEED=$t $J/b_ndi.sbatch)"; done
squeue -u $USER -o "%.9i %.26j %.3t %.10M %R"
