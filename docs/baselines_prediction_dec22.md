# Filed prediction: four published remedies as baselines (written 22 Dec 2026, 13:03 EST, before any of these runs started)

History of this file. At 12:45 I submitted two other arms (the authors' inverse-dynamics term with SIGReg on the latent action, and SVReg). The author rejected them as baselines, and I cancelled every job at 12:55, before any training finished and before any evaluation started. No success value of those arms exists.

The four baselines are published works that name the same problem, namely that the planner leaves the training data and the imagined moves are then unrealistic. Each one is re-implemented on the PLAIN top level of H-JEPA (training seed 42), with the hyperparameters of its paper, fixed before the runs. The full specification is in `/scratch/js16012/tmp/bl22/SPEC.md` (copied to `docs/baselines_spec_dec22.md`).

1. AWM (Agrawal et al. 2025, arXiv 2512.09929): one epoch of adversarial fine-tuning at learning rate 1e-5. Perturbation scales from the paper's task families: 0.20 (state) and 0.08 (action) in AntMaze and FourRoom, 0.05 and 0.02 in Push-T, Cube and Scene.
2. ACID (Seo et al. 2026, arXiv 2607.02403): an inverse-dynamics consistency cost in the level-2 planner with the adaptive weight, lambda = 0.07.
3. GRASP (Psenka et al. 2026, arXiv 2602.00475): its planner at level 2, with the paper's default settings.
4. Skill-JEPA (Coddou et al. 2026, arXiv 2611.26825): a conditional VAE action space at the top level, beta = 0.01, trained from scratch.

Runs: AntMaze, FourRoom, Push-T, Cube and Scene. Evaluation: the same 50 standard tasks and planner seeds 42/43/44 as the plain and residual rows.

Reference values at training seed 42 (mean over planner seeds), plain / residual: AntMaze 42.0 / 51.3, FourRoom 67.3 / 98.7, Push-T 37.3 / 45.3, Cube 44.7 / 53.3, Scene 49.3 / 42.0.

What I already know. Earlier runs with a constant-weight inverse-dynamics cost on the plain model (not ACID's adaptive weight, and an inverse model fitted on imagined transitions) gave a gain in Cube, a loss in AntMaze and no change in Push-T, mostly at one planner seed. A state-conditioned action prior used as a planner cost gave a gain in Cube and no change in AntMaze and Push-T. These inform predictions 2 and 4.

Predictions:
1. AWM: within 5 points of plain in the mean over the environments that finish. AWM trains the model to give the same next state for a perturbed state, so I expect its keep share to be at or below the keep share of plain.
2. ACID: at least 5 points above plain in Cube, and not above plain in AntMaze.
3. GRASP: not more than 5 points above plain in the mean over the environments that finish.
4. Skill-JEPA at the top level: within 5 points of plain in the mean over the environments that finish.
5. In FourRoom, residual stays at least 15 points above each of the four baselines.

Reporting rule: every environment whose evaluation finishes before the deadline is reported, whatever its value. An environment that does not finish is marked as not finished. No environment and no baseline is dropped after its result is seen.
