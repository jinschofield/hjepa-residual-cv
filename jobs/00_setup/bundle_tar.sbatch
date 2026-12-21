#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --job-name=bundle_tar
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
B=/scratch/js16012/burst_kit/reacher_bundle; rm -rf $B/shims/*; cp -rL /scratch/js16012/tmp/osmesa_shim /scratch/js16012/tmp/libgl_shim $B/shims/
bash -n $B/jobs/setup.sbatch && bash -n $B/jobs/reacher_base.sbatch && bash -n $B/jobs/common.sh && echo "syntax ok"
cd /scratch/js16012/burst_kit; rm -rf burst_reacher; cp -r reacher_bundle burst_reacher; tar czf burst_reacher.tar.gz burst_reacher && rm -rf burst_reacher; ls -la --block-size=M burst_reacher.tar.gz; tar tzf burst_reacher.tar.gz | head -30
