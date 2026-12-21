Reacher on NYU Cloud Bursting, bundle of 4 Dec 2026.
Unpack so that this folder is /scratch/js16012/burst_reacher. Then, from the Code Server terminal (N = cat /proc/sys/kernel/hostname):
  ssh N 'mkdir -p /scratch/js16012/burst_reacher/logs; /opt/slurm/bin/sbatch /scratch/js16012/burst_reacher/jobs/setup.sbatch'
  ssh N '/opt/slurm/bin/squeue -u js16012'
  tail -40 /scratch/js16012/burst_reacher/logs/burst_setup_*.out
After "setup finished" with SMOKE_OK:
  ssh N '/opt/slurm/bin/sbatch /scratch/js16012/burst_reacher/jobs/reacher_base.sbatch'
Account: csci_ga_2271-2026fa (300 GPU-hours; first wave capped at 60). Training data: first 9,800 episodes only; the last 200 are validation and are never trained on.
