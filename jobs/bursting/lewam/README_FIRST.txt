External baselines on our tasks (Bursting + Torch CPU). Bundle of 9 Dec 2026, unpacks to /scratch/js16012.

All baselines run on OUR 50 tasks per environment through OUR harness (h_jepa/planning_eval.py: our success rules and
step budgets), planner seeds 42 43 44. No model is trained on held-out task episodes (lw_check.sh -> SPLITCHECK PASS).

A. LeWM with its own CEM planner (evaluation only) on our single-level models <env>_lewm and <env>_lewm_resid.
   300 samples, 30 iterations, 30 elites, horizon 5 x 5 actions, replan every 25 actions, cost on the last state.
   Results: $H/results/<model>/<eval config>_lewmcem[_o25|_hard_o25]/p<seed>. Bursting jobs: cem_chain.sh (CV account).
   Push-T models live on Torch: Torch CPU job cem_torch_cpu.sbatch.
B. (Context only, Push-T, Torch CPU, already measured.) LeWAM's released checkpoint was trained jointly with a
   goal-conditioned policy, so it is not a pure world-model baseline even with the policy switched off:
   policy proposals 70/70/72, Gaussian proposals 10/6/2. GCBC, HIQL and LeWAM retraining are DROPPED (9 Dec, user
   decision: compare only against baselines that do not train in a goal-conditioned manner). Their scripts stay in
   jobs/ but are not to be submitted.
C. LeWM with OUR gradient planner = our single-level ordinary models (<env>_lewm), already evaluated; label as baseline.

Unpack (Code Server terminal), then check:
  cd /scratch/js16012 && scp js16012@10.32.51.10:/scratch/js16012/burst_kit/burst_lewam.tar.gz . && tar xzf burst_lewam.tar.gz --checkpoint=2000
  N=$(cat /proc/sys/kernel/hostname); ssh $N 'bash /scratch/js16012/burst_lewam/jobs/lw_check.sh'

Wave 1 (Thu 10 Dec)
  Bursting:  ssh $N 'ONLY="fourroom cube scene reacher ant" bash /scratch/js16012/burst_lewam/jobs/cem_chain.sh'
  Torch:     sbatch --export=ALL,E=pusht /scratch/js16012/burst_lewam/jobs/lw_torch_cpu.sbatch
             sbatch --export=ALL,E=pusht,MODELS=pusht_lewm /scratch/js16012/burst_lewam/jobs/cem_torch_cpu.sbatch
             sbatch --export=ALL,E=pusht,MODELS=pusht_lewm_resid /scratch/js16012/burst_lewam/jobs/cem_torch_cpu.sbatch
Wave 2: DINO-WM and PLDM (not goal-conditioned) are being built; commands will be added here after their CPU smoke.
Status:  ssh $N 'bash /scratch/js16012/burst_lewam/jobs/lw_status.sh'   (15 minutes after a training start: the first
  "[lewam] ep" line gives seconds per epoch; out of memory -> resubmit with LW_EXTRA="train.encoder_checkpoint_chunks=4")

Jobs: partition c12m85-a100-1, one A100 each. A training job stops 45 minutes before its 12-hour limit, keeps the
per-epoch checkpoint (lewam_full.pt) and resubmits itself (at most 3 times); it evaluates at the end. The chain scripts
skip finished work and anything already queued. Torch smoke logs of these job bodies: burst_lewam/torch_smoke/.
