burst_hier (Dec 9): the hierarchy on the frozen residual lower level ("rlb"), Cloud Bursting.

Grid: lower level {plain = authors' level 1 (existing l2o_* arms), residual = <env>_lewm_resid} x top level {plain l2o_fixed2,
residual l2o_fact_fixed2_resid, length loss l2o_rand_uni, both l2o_fact_uni_resid} x {AntMaze, FourRoom, Push-T, Cube} x training seeds
42 43 44 x planner seeds 42 43 44. Normal goals everywhere; far goals in FourRoom (3 doors, far_c3) and AntMaze (5 cells, ant_l2_seg_d5).

CAVEAT for every report: in the plain-lower row all three top-level seeds share ONE level 1 (the authors' seed-42 model); in the
residual-lower row each top-level seed sits on its OWN lower-level seed (42, 43, 44). Seed spread is therefore not comparable between rows.
Also: Push-T on the "fallback" path (training file not on Bursting) has training seed 42 only. The FourRoom far baseline at training seed 42
(cpu_c3) was run on CPU nodes; seeds 43 44 and all rlb models run on GPU (far_c3), same settings.

Waves (all from jobs/hier_chain.sh, run through ssh to the node; safe to re-run, skips finished or queued work, resubmits after NODE_FAIL):
  WAVE=1  CV account: lower seeds 43 44, each with its flat-planner evaluation (planner seeds 42 43 44) - residual in FourRoom, AntMaze,
          Cube (+ Push-T if "full"), ordinary single level (mode full, *_lewm) in FourRoom and Cube - and the far-goal baselines at
          training seeds 43 44 (AntMaze d5, FourRoom far_c3). Flat results: results/<model>_s<seed>/<env>_flat/p<planner seed>.
  WAVE=2  DL account: level-1 caches + the top levels (one arm x three seeds per GPU)
  WAVE=3  DL account: evaluations (three planner seeds per GPU), re-run as models land
Checks: jobs/hier_check.sh (prerequisites, Push-T path), jobs/hier_status.sh (progress, results, GPU-hours used).
Every evaluated twin is checked first: rlb twins must carry their lower seed's exact level 1 (sha256 of the state_dict) with mode resid;
baseline twins must have the md5 of Torch's copy.
