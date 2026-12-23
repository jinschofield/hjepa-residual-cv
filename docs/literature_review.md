# Literature review: the residual predictor and the length loss

December 8, 2026. BibTeX keys are in `refs_dec8.bib` (same folder).

## How I checked each entry

- I read every arXiv entry's abstract from the arXiv record for that id. The title, authors and date in this file come from that record.
- I read the full text (arXiv HTML) where an entry makes a technical claim, for example "predicts the difference". The "Verified" line says which.
- I list a venue only when the arXiv page states it. Otherwise I write "arXiv preprint".
- Two classics have no arXiv version. I checked them through the Crossref DOI record and, for the options paper, the authors' PDF.
- Search results were only leads. Nothing here is cited from a search summary.

## Set-up shared by both projects

My system is a hierarchical JEPA world model. The encoder maps pixels to latent states. The low level predicts with primitive actions. The high level predicts with latent actions: learned codes for macro-actions. I plan by gradient descent over latent actions with a receding horizon. I clip candidate plans to the 2nd–98th percentile of the latent actions seen in training. I test on AntMaze, FourRoom, Push-T, Cube, Scene and Reacher.

### Base papers

**zhang2026hjepa.** Wancong Zhang, Basile Terver, Michael Rabbat, Yann LeCun, Randall Balestriero. *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning.* arXiv preprint, 2026. arXiv:2610.06805. https://arxiv.org/abs/2610.06805
- What it does: It trains a stack of action-conditioned JEPAs end to end. Each level predicts farther ahead in its own latent space. Planning goes top-down, and each level's predictions become subgoals for the level below. A three-level hierarchy raises Visual AntMaze success from 18% to 73%.
- Planner details I checked: it optimises action sequences at every level by gradient descent. It initialises macro-action candidates from a Gaussian fitted to the training macro-actions. It clips candidates to the per-dimension 2nd–98th percentiles after every step.
- Relation: This is my base system. Its conclusion lists "training upper levels on variable-duration segments instead of fixed strides" as future work, which is Project 2.
- Verified: abstract and full text, https://arxiv.org/html/2610.06805

**maes2026lewm.** Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, Randall Balestriero. *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels.* arXiv preprint, 2026. arXiv:2603.19312. https://arxiv.org/abs/2603.19312
- What it does: It trains a JEPA end to end from pixels with two losses: next-embedding prediction and SIGReg, a Gaussian regulariser on the latents. The predictor is a 6-layer transformer. Actions enter through AdaLN initialised to zero, and a projector follows the predictor.
- Relation: This is the flat base model. The paper writes its predictor as a direct next-embedding map, with no state-level skip from input to output.
- Verified: abstract and full text, https://arxiv.org/html/2603.19312

**zhang2026hwm.** Wancong Zhang, Basile Terver, Artem Zholus, Soham Chitnis, Harsh Sutaria, Mido Assran, ..., Nicolas Ballas. *Hierarchical Planning with Latent World Models.* CoRL 2026. arXiv:2604.03208. https://arxiv.org/abs/2604.03208
- What it does: HWM is a two-level JEPA world model that shares one latent space across levels. An action encoder compresses chunks of primitive actions into latent macro-actions. It plans top-down with CEM, and the first high-level prediction is the subgoal for the low level.
- Details I checked: it stores the last 4096 training macro-actions in a buffer. At plan time it uses their per-dimension mean and standard deviation to start CEM. It clips samples to the per-dimension 2% and 98% quantiles. On Franka and Push-T it samples random waypoint indices, so high-level segments already vary in length. On Diverse Maze it uses a fixed stride (6 to 14 tested).
- Relation: The percentile box that both my projects act on comes from here. It is also prior work for Project 2: variable-length high-level segments are not new.
- Verified: abstract and full text, https://arxiv.org/html/2604.03208

---

# Project 1 (CV course): the residual predictor (model exploitation)

My change: I replace `next = predictor(state, latent action)` by `next = state + predictor(state, latent action)`. Planning success goes up in all six environments. My account has two parts:
1. The plain predictor re-synthesises the whole state. So a small change to an imagined state is erased within one step (forward share 0.12–0.65, against 0.75–0.99 with the residual). The search gradient fades over the plan.
2. An oversized latent action makes the imagined move overshoot (up to 2.6x at 4x scale). The planner then believes impossible moves.

My causal tests block the identity gradient path, and snap imagined states to real ones.

## A. Residual, delta and "predict the change" dynamics

I list the closest prior work first. For each entry I say where the residual is: in state space, in latent space, or nowhere.

### A1. Residual latent predictors in JEPA-style world models for planning (closest)

**hauri2026ctwm.** Michael Hauri, Peter Buttaroni, Fabian A. Mikulasch, Friedemann Zenke. *Learning Commute-Time-Preserving World Models for Planning.* arXiv preprint, 2026. arXiv:2610.01373. https://arxiv.org/abs/2610.01373
- What it does: CTWM is a JEPA world model whose predictor outputs a latent displacement: ẑ' = z + T(z, a). It adds a penalty on the size of T(z, a) and a log-determinant regulariser. It proves the latent distances then match commute times. It plans with CEM, and with Adam in an appendix.
- Its residual ablation (success %, mean over Reacher, Cube, Two-Room, Push-T, 3 seeds):
  - SIGReg, non-residual: 82.1. SIGReg, residual: 84.7.
  - Log-det, non-residual: 86.4. Log-det, residual: 91.6.
  - Per environment the residual is mixed under SIGReg. Reacher goes 83.3 to 81.8. Push-T goes 91.5 to 88.7. Cube goes 64.8 to 78.0.
- Residual location: latent space. This is the same parameterisation as mine.
- Relation: This is the closest prior work. Residual next-latent prediction for JEPA planning already exists and was already compared against the direct predictor on four of my six environments. Its motivation is latent geometry, not gradient flow through the plan, and it is a flat model.
- Verified: abstract and full text (method section 3.3, Table 2, Appendix F.2), https://arxiv.org/html/2610.01373

**kipf2020cswm.** Thomas Kipf, Elise van der Pol, Max Welling. *Contrastive Learning of Structured World Models.* ICLR 2020. arXiv:1911.12247. https://arxiv.org/abs/1911.12247
- What it does: C-SWM learns object-factored latent states with a contrastive loss. A graph neural network predicts updates Δz, and the next state is z + Δz. The paper calls this additive form an inductive bias that models actions as translations in latent space.
- Residual location: latent space. It is evaluated on prediction ranking, not on planning.
- Relation: This is an early residual latent world model. It gives the "actions are translations" motivation, which differs from my gradient account.
- Verified: abstract and full text, https://arxiv.org/html/1911.12247

**saanum2024plsm.** Tankred Saanum, Peter Dayan, Eric Schulz. *Simplifying Latent Dynamics with Softly State-Invariant World Models.* arXiv preprint, 2024. arXiv:2401.17835. https://arxiv.org/abs/2401.17835
- What it does: PLSM predicts the change in the latent state that an action causes. It regularises that change to depend little on the state. The authors use it for planning and RL.
- Residual location: latent space.
- Relation: This is residual latent prediction used for control. CTWM cites it for its penalty on large changes.
- Verified: abstract and full text, https://arxiv.org/html/2401.17835

**zhang2026deltajepa.** Zhenghao Zhang, Yuanxiang Wang, Zhenyu Guan, ..., Jungang Xu. *Delta-JEPA: Learning Action-Sensitive World Models via Latent Difference Decoding.* arXiv preprint, 2026. arXiv:2606.31232. https://arxiv.org/abs/2606.31232
- What it does: It adds a decoder that recovers the executed action from the latent displacement z_{t+1} − z_t. This keeps adjacent latents apart and makes them action-sensitive. Planning improves on four visual control tasks.
- Residual location: the latent difference is a supervision target. The forward predictor itself is drawn as a direct map ẑ_{t+1} from (z_t, a_t).
- Relation: Related. It uses latent differences for the encoder, not as the predictor's output form.
- Verified: abstract and full text, https://arxiv.org/html/2606.31232

**strohm2026plannable.** Florian Strohm, Patrick Wagner, Jannik Schwab, Marco Huber. *Keeping JEPA World Models Plannable When Little of the Frame Moves.* arXiv preprint, 2026. arXiv:2610.03137. https://arxiv.org/abs/2610.03137
- What it does: On a pushing benchmark with small objects, a LeWM model fails. Its rollouts are no better than copying the current latent forward. An inverse-dynamics auxiliary loss repairs the encoder and planning.
- Residual location: none. The copy-forward model is used as a baseline.
- Relation: It shows that "next ≈ current" is the trivial baseline in these latents. A residual predictor starts from that baseline by construction.
- Verified: abstract and full text, https://arxiv.org/html/2610.03137

**terver2025jepawms.** Basile Terver, Tsung-Yen Yang, Jean Ponce, Adrien Bardes, Yann LeCun. *What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?* Transactions on Machine Learning Research. arXiv:2512.24497. https://arxiv.org/abs/2512.24497
- What it does: It studies the design choices of JEPA world models for planning: planner, multistep rollout loss, encoder, predictor architecture (including AdaLN-zero), and scale. CEM with an L2 cost does best overall. GD and Adam planners do well on smooth tasks but fail on navigation and contact-rich tasks because of local minima.
- A point I checked in its appendix: it says residual transformer blocks have Jacobian I + J_block, with a spectral norm usually above one. It uses this to argue that errors grow along rollouts.
- Residual location: inside the transformer blocks only. There is no state-level skip.
- Relation: It contrasts with my account. It treats the identity term as a source of error growth; I treat it as the path that keeps the search gradient alive.
- Verified: abstract and full text, https://arxiv.org/html/2512.24497

### A2. Residual targets in state-space dynamics models

**deisenroth2015pilco.** Marc Peter Deisenroth, Dieter Fox, Carl Edward Rasmussen. *Gaussian Processes for Data-Efficient Learning in Robotics and Control.* IEEE TPAMI 37(2):408–423, 2015. arXiv:1502.02860. https://arxiv.org/abs/1502.02860
- What it does: This is the journal version of PILCO. A Gaussian process models the dynamics, and the policy is improved with analytic gradients. The training targets are differences Δ_t = x_{t+1} − x_t.
- A point I checked: the paper says the difference targets encode a prior mean m(x) = x. Off the training data, predictions stay at the current state instead of falling to zero.
- Residual location: state space.
- Relation: This is the classic source of the delta target. Its off-data argument is close to my overshoot finding: with an identity prior, unfamiliar inputs default to "no move".
- Verified: abstract and full text (Section III-A), https://arxiv.org/html/1502.02860

**nagabandi2018mbmf.** Anusha Nagabandi, Gregory Kahn, Ronald S. Fearing, Sergey Levine. *Neural Network Dynamics for Model-Based Deep Reinforcement Learning with Model-Free Fine-Tuning.* arXiv preprint, 2017. arXiv:1708.02596. https://arxiv.org/abs/1708.02596
- What it does: A neural dynamics model drives MPC, and model-free fine-tuning follows. The model predicts the change in state: ŝ_{t+1} = s_t + f(s_t, a_t).
- A point I checked: its stated reason is that consecutive states are too similar, so the action seems to have little effect on a direct output.
- Residual location: state space.
- Relation: This is a direct precedent for my reason (a). A direct model struggles to express small action-driven changes. It concerns learning, not gradients through a plan.
- Verified: abstract and full text, https://arxiv.org/html/1708.02596

**chua2018pets.** Kurtland Chua, Roberto Calandra, Rowan McAllister, Sergey Levine. *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models.* NeurIPS 2018. arXiv:1805.12114. https://arxiv.org/abs/1805.12114
- What it does: PETS uses an ensemble of probabilistic networks with trajectory sampling and CEM-based MPC. Its appendix states the model predicts Δs_{t+1}, with s_{t+1} = s_t + Δs_{t+1}, following Deisenroth et al.
- Residual location: state space.
- Relation: It shows the delta target is the default in state-based model-based RL.
- Verified: abstract and full text (appendix), https://arxiv.org/html/1805.12114

**janner2019mbpo.** Michael Janner, Justin Fu, Marvin Zhang, Sergey Levine. *When to Trust Your Model: Model-Based Policy Optimization.* NeurIPS 2019. arXiv:1906.08253. https://arxiv.org/abs/1906.08253
- What it does: MBPO bounds the return gap of model-based policy optimisation. It uses short model rollouts branched from real states. It builds on the PETS-style probabilistic ensemble.
- Residual location: the paper text I read does not state a delta target. I do not claim one.
- Relation: It is a background source for "trust the model only near data" (topic C).
- Verified: abstract and full text, https://arxiv.org/html/1906.08253

**lambert2022compounding.** Nathan Lambert, Kristofer Pister, Roberto Calandra. *Investigating Compounding Prediction Errors in Learned Dynamics Models.* arXiv preprint, 2022. arXiv:2203.09637. https://arxiv.org/abs/2203.09637
- What it does: It studies how system, data and training choices shape long-horizon error. It compares the delta-state form s_{t+1} = s_t + f(s_t, a_t) against the true-state form s_{t+1} = f(s_t, a_t).
- Finding I checked: the delta form can help, but the gain is not consistent across systems.
- Residual location: state space, compared directly against the direct form.
- Relation: This is the clearest prior head-to-head of residual against direct prediction for long rollouts. It measures prediction error, not planning gradients.
- Verified: abstract and full text, https://arxiv.org/html/2203.09637

**lutter2021learning.** Michael Lutter, Leonard Hasenclever, Arunkumar Byravan, Gabriel Dulac-Arnold, Piotr Trochim, Nicolas Heess, Josh Merel, Yuval Tassa. *Learning Dynamics Models for Model Predictive Agents.* arXiv preprint, 2021. arXiv:2109.14311. https://arxiv.org/abs/2109.14311
- What it does: It compares design choices for learned models used by MPC on DeepMind Control. The choices include ensembling, stochasticity, multi-step training and time-step size.
- A point I checked: it calls the delta form an "integrator", x̂_{i+1} = x_i + Δt f(x_i, u_i). It says this form gives more stable long-term prediction and is widely used.
- Residual location: state space.
- Relation: Support. It is a practitioner summary that the residual form is standard.
- Verified: abstract and full text, https://arxiv.org/html/2109.14311

**nagabandi2019pddm.** Anusha Nagabandi, Kurt Konoglie, Sergey Levine, Vikash Kumar. *Deep Dynamics Models for Learning Dexterous Manipulation.* arXiv preprint, 2019. arXiv:1909.11652. https://arxiv.org/abs/1909.11652
- What it does: PDDM learns ensemble dynamics models and plans with a sampling-based MPC for dexterous hand tasks.
- Residual location: I read only the abstract, which does not state the target. I do not claim a delta target.
- Relation: Background. Sampling-based MPC on learned models, without gradient planning.
- Verified: abstract only, https://arxiv.org/abs/1909.11652

### A3. Integrators and physics-structured dynamics

**chen2018neuralode.** Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt, David Duvenaud. *Neural Ordinary Differential Equations.* arXiv preprint, 2018. arXiv:1806.07366. https://arxiv.org/abs/1806.07366
- What it does: It parameterises the derivative of a hidden state with a network and integrates it with an ODE solver. It presents continuous-depth residual networks.
- Residual location: the hidden state, as the limit of x + f(x).
- Relation: Analogy. My residual predictor is one Euler step of a learned latent vector field.
- Verified: abstract, https://arxiv.org/abs/1806.07366

**sanchezgonzalez2020gns.** Alvaro Sanchez-Gonzalez, Jonathan Godwin, Tobias Pfaff, Rex Ying, Jure Leskovec, Peter W. Battaglia. *Learning to Simulate Complex Physics with Graph Networks.* ICML 2020. arXiv:2002.09405. https://arxiv.org/abs/2002.09405
- What it does: GNS predicts per-particle accelerations with message passing. An Euler integrator updates velocity and position.
- Residual location: state space, through an explicit integrator.
- Relation: It shows that long, stable learned rollouts usually predict a change and integrate it.
- Verified: abstract and full text, https://arxiv.org/html/2002.09405

**battaglia2016interaction.** Peter W. Battaglia, Razvan Pascanu, Matthew Lai, Danilo Rezende, Koray Kavukcuoglu. *Interaction Networks for Learning about Objects, Relations and Physics.* NIPS 2016. arXiv:1612.00222. https://arxiv.org/abs/1612.00222
- What it does: It models objects and relations with networks over graphs and predicts physical dynamics such as n-body motion.
- Residual location: I read only the abstract. I do not claim a specific target here.
- Relation: Background for object-based learned simulators; GNS extends it.
- Verified: abstract, https://arxiv.org/abs/1612.00222

**greydanus2019hnn.** Sam Greydanus, Misko Dzamba, Jason Yosinski. *Hamiltonian Neural Networks.* NeurIPS 2019. arXiv:1906.01563. https://arxiv.org/abs/1906.01563
- What it does: It learns a Hamiltonian with a network and takes the dynamics from its derivatives. The model conserves an energy-like quantity and generalises better than a plain network.
- Residual location: state space, as a learned vector field that is integrated.
- Relation: Background. Structure on the update, not on the next state, gives stable rollouts.
- Verified: abstract, https://arxiv.org/abs/1906.01563

**cranmer2020lnn.** Miles Cranmer, Sam Greydanus, Stephan Hoyer, Peter Battaglia, David Spergel, Shirley Ho. *Lagrangian Neural Networks.* ICLR 2020 workshop. arXiv:2003.04630. https://arxiv.org/abs/2003.04630
- What it does: It parameterises arbitrary Lagrangians with networks, without canonical coordinates.
- Residual location: state space (integrated equations of motion).
- Relation: Background, same family as HNN.
- Verified: abstract, https://arxiv.org/abs/2003.04630

**lutter2019delan.** Michael Lutter, Christian Ritter, Jan Peters. *Deep Lagrangian Networks: Using Physics as Model Prior for Deep Learning.* ICLR 2019. arXiv:1907.04490. https://arxiv.org/abs/1907.04490
- What it does: It embeds Lagrangian mechanics in a network to learn robot dynamics for control.
- Residual location: state space (physics-structured).
- Relation: Background. Physics priors for models used in control.
- Verified: abstract, https://arxiv.org/abs/1907.04490

### A4. Linear and Koopman latent dynamics

**watter2015e2c.** Manuel Watter, Jost Tobias Springenberg, Joschka Boedecker, Martin Riedmiller. *Embed to Control: A Locally Linear Latent Dynamics Model for Control from Raw Images.* NIPS 2015. arXiv:1506.07365. https://arxiv.org/abs/1506.07365
- What it does: E2C learns a VAE latent space from images in which the dynamics are locally linear. It then runs optimal control in that space.
- Residual location: none explicit. The transition is a locally linear map.
- Relation: An early latent model built to be plannable. It constrains the transition's form, as I do with the identity term.
- Verified: abstract, https://arxiv.org/abs/1506.07365

**lusch2018koopman.** Bethany Lusch, J. Nathan Kutz, Steven L. Brunton. *Deep learning for universal linear embeddings of nonlinear dynamics.* arXiv preprint, 2017. arXiv:1712.09707. https://arxiv.org/abs/1712.09707
- What it does: It learns Koopman eigenfunctions with an autoencoder, so the dynamics become linear in the learned coordinates.
- Residual location: none. The latent update is a linear operator.
- Relation: Background. A linear operator near identity is the linear analogue of my residual predictor.
- Verified: abstract, https://arxiv.org/abs/1712.09707

**li2020koopman.** Yunzhu Li, Hao He, Jiajun Wu, Dina Katabi, Antonio Torralba. *Learning Compositional Koopman Operators for Model-Based Control.* arXiv preprint, 2019. arXiv:1910.08264. https://arxiv.org/abs/1910.08264
- What it does: It learns object-centric Koopman embeddings with graph networks, for a variable number of objects, and uses them for control.
- Residual location: none (linear latent operator).
- Relation: Background for linear latent dynamics in control.
- Verified: abstract, https://arxiv.org/abs/1910.08264

**you2026predictability.** Hanzhe You, Yonggang Zhang, Maohao Ran, Zhiqin Yang, Zhenyuan Zhang, Wei Xue, ..., Yike Guo. *A Control Theory of Predictability in Latent World Models.* arXiv preprint, 2026. arXiv:2607.10362. https://arxiv.org/abs/2607.10362
- What it does: It argues that the planner queries the model on states its candidate actions reach, not on training data. It bounds planner suboptimality by the plan-cost error at the chosen plan. The off-manifold term dominates and data-averaged error does not track it.
- Residual location: none. It is an analysis.
- Relation: Support for both parts of my account. Error at planner-reached states (like an overshoot) is what matters. Also listed under C.
- Verified: abstract and full text, https://arxiv.org/html/2607.10362

### A5. Recurrent and image-space world models (where the residual is, or is not)

**hafner2019planet.** Danijar Hafner, Timothy Lillicrap, Ian Fischer, Ruben Villegas, David Ha, Honglak Lee, James Davidson. *Learning Latent Dynamics for Planning from Pixels.* arXiv preprint, 2018. arXiv:1811.04551. https://arxiv.org/abs/1811.04551
- What it does: PlaNet learns a recurrent state-space model (RSSM) from pixels and plans with CEM in latent space. It compares the RSSM with a purely deterministic GRU and a purely stochastic model, and both parts matter.
- Residual location: no explicit z + f. The deterministic path is a GRU, whose gate mixes the old state with a candidate.
- Relation: A gated recurrent update gives an identity-like path. This is the soft version of my explicit residual.
- Verified: abstract and full text, https://arxiv.org/html/1811.04551

**hafner2020dreamer.** Danijar Hafner, Timothy Lillicrap, Jimmy Ba, Mohammad Norouzi. *Dream to Control: Learning Behaviors by Latent Imagination.* arXiv preprint, 2019. arXiv:1912.01603. https://arxiv.org/abs/1912.01603
- What it does: Dreamer learns behaviour by backpropagating value gradients through imagined RSSM rollouts.
- Residual location: same RSSM as PlaNet (gated recurrence).
- Relation: It is the main prior case of gradients through a learned latent model over many steps (topic B).
- Verified: abstract and full text, https://arxiv.org/html/1912.01603

**hafner2021dreamerv2.** Danijar Hafner, Timothy Lillicrap, Mohammad Norouzi, Jimmy Ba. *Mastering Atari with Discrete World Models.* ICLR 2021. arXiv:2010.02193. https://arxiv.org/abs/2010.02193
- What it does: DreamerV2 uses discrete latents in the RSSM and learns Atari behaviour purely in imagination.
- Residual location: gated recurrence, as in PlaNet.
- Relation: Background.
- Verified: abstract, https://arxiv.org/abs/2010.02193

**hafner2023dreamerv3.** Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap. *Mastering Diverse Domains through World Models.* arXiv preprint, 2023. arXiv:2301.04104. https://arxiv.org/abs/2301.04104
- What it does: DreamerV3 solves over 150 tasks with one configuration, using an RSSM world model.
- Residual location: gated recurrence.
- Relation: Background.
- Verified: abstract, https://arxiv.org/abs/2301.04104

**zhou2024dinowm.** Gaoyue Zhou, Hengkai Pan, Yann LeCun, Lerrel Pinto. *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning.* arXiv preprint, 2024. arXiv:2411.04983. https://arxiv.org/abs/2411.04983
- What it does: A ViT predictor with a causal mask predicts the next DINOv2 patch features under teacher forcing. Planning uses MPC with CEM. The authors also try gradient descent and find that CEM does better.
- Residual location: none stated. The predictor outputs the next latent directly.
- Relation: Contrast. A direct JEPA-style predictor where GD planning underperforms. My residual predictor targets that GD weakness.
- Verified: abstract and full text, https://arxiv.org/html/2411.04983

**sobal2025pldm.** Vlad Sobal, Wancong Zhang, Kyunghyun Cho, Randall Balestriero, Tim G. J. Rudner, Yann LeCun. *Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models.* arXiv preprint, 2025. arXiv:2502.14819. https://arxiv.org/abs/2502.14819
- What it does: It compares RL with planning on a latent dynamics model (PLDM) from reward-free offline data in navigation. Planning generalises better to new layouts and to suboptimal data.
- Residual location: the paper writes the predictor as ẑ_t = f(ẑ_{t−1}, a_{t−1}). I did not check its code.
- Relation: Background. It names backpropagating through the model as future work.
- Verified: abstract and full text, https://arxiv.org/html/2502.14819

**assran2025vjepa2.** Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, ..., Nicolas Ballas. *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning.* arXiv preprint, 2025. arXiv:2506.09985. https://arxiv.org/abs/2506.09985
- What it does: V-JEPA 2-AC is a 300M-parameter block-causal transformer. It predicts the next frame representation from actions and past states. Planning minimises an L1 goal distance with CEM in a receding horizon.
- Residual location: none stated. The predictor outputs next-state representations.
- Relation: Background. A direct JEPA predictor with sampling-based planning.
- Verified: abstract and full text, https://arxiv.org/html/2506.09985

**bar2025nwm.** Amir Bar, Gaoyue Zhou, Danny Tran, Trevor Darrell, Yann LeCun. *Navigation World Models.* CVPR 2025. arXiv:2412.03572. https://arxiv.org/abs/2412.03572
- What it does: NWM is a conditional diffusion transformer that predicts future egocentric frames from past frames and navigation actions. It plans by simulating trajectories and scoring them.
- Residual location: none. It generates the next frame.
- Relation: Background. Generative rather than residual prediction.
- Verified: abstract and full text, https://arxiv.org/html/2412.03572

**hansen2024tdmpc2.** Nicklas Hansen, Hao Su, Xiaolong Wang. *TD-MPC2: Scalable, Robust World Models for Continuous Control.* ICLR 2024. arXiv:2310.16828. https://arxiv.org/abs/2310.16828
- What it does: It learns a decoder-free latent model with a value function and plans with MPPI-style local trajectory optimisation. The latent dynamics are z' = d(z, a, e), followed by SimNorm.
- Residual location: none. SimNorm normalises the output, so a plain z + f form would not survive it.
- Relation: Contrast. A strong latent planner with a direct predictor.
- Verified: abstract and full text, https://arxiv.org/html/2310.16828

**hansen2022tdmpc.** Nicklas Hansen, Xiaolong Wang, Hao Su. *Temporal Difference Learning for Model Predictive Control.* arXiv preprint, 2022. arXiv:2203.04955. https://arxiv.org/abs/2203.04955
- What it does: TD-MPC combines a short-horizon latent model for planning with a learned terminal value.
- Residual location: none stated.
- Relation: Background.
- Verified: abstract and full text, https://arxiv.org/html/2203.04955

**schrittwieser2020muzero.** Julian Schrittwieser, Ioannis Antonoglou, Thomas Hubert, Karen Simonyan, Laurent Sifre, Simon Schmitt, ..., David Silver. *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model.* arXiv preprint, 2019. arXiv:1911.08265. https://arxiv.org/abs/1911.08265
- What it does: MuZero plans with tree search over a learned latent model. Its dynamics function uses the same residual convolutional tower as its representation function.
- Residual location: inside the network blocks. There is no stated z + f at the state level.
- Relation: Like LeWM, residual blocks inside a predictor are not the same as a state-level identity path.
- Verified: abstract and full text, https://arxiv.org/html/1911.08265

**ha2018worldmodels.** David Ha, Jürgen Schmidhuber. *World Models.* arXiv preprint, 2018. arXiv:1803.10122. https://arxiv.org/abs/1803.10122
- What it does: A VAE and an MDN-RNN form a world model. A small controller is trained, even entirely inside the model's "hallucinated dream", and transferred back.
- Residual location: none stated.
- Relation: Background, and an early use of "hallucinated" for imagined rollouts (topic C).
- Verified: abstract, https://arxiv.org/abs/1803.10122

### A6. Other "residual" world models (different meaning of residual)

**micheli2024deltairis.** Vincent Micheli, Eloi Alonso, François Fleuret. *Efficient World Models with Context-Aware Tokenization.* ICML 2024. arXiv:2406.19320. https://arxiv.org/abs/2406.19320
- What it does: Δ-IRIS encodes stochastic deltas between time steps with a discrete autoencoder. A transformer predicts future deltas.
- Residual location: the token space between frames.
- Relation: A delta-based generative world model for RL, not for gradient planning.
- Verified: abstract, https://arxiv.org/abs/2406.19320

**zhang2026rlawm.** Xinyu Zhang, Zhengtong Xu, Yutian Tao, Yeping Wang, Yu She, Abdeslam Boularias. *Learning Visual Feature-Based World Models via Residual Latent Action.* NeurIPS 2026. arXiv:2605.07079. https://arxiv.org/abs/2605.07079
- What it does: It encodes the residual between DINO tokens of two frames into a compact "residual latent action". A flow-matching model predicts that code from actions. The authors say direct feature regression gives blurry or collapsed predictions.
- Residual location: DINO feature space, through a learned code.
- Relation: Support for predicting change instead of the whole state. Its reason is prediction quality, not planning gradients.
- Verified: abstract and full text, https://arxiv.org/html/2605.07079

**mei2025irwm.** Jianbiao Mei, Yu Yang, Xuemeng Yang, Licheng Wen, Jiajun Lv, Botian Shi, Yong Liu. *Vision-Centric 4D Occupancy Forecasting and Planning via Implicit Residual World Models.* ICRA 2026. arXiv:2510.16729. https://arxiv.org/abs/2510.16729
- What it does: IR-WM keeps the previous bird's-eye-view features as a prior and predicts only the residual change, for driving.
- Residual location: BEV feature space.
- Relation: Support from another domain. Its reason is not spending capacity on a static background.
- Verified: abstract, https://arxiv.org/abs/2510.16729

**zhang2026reswm.** Jseen Zhang, Gabriel Adineera, Jinzhou Tan, Jinoh Kim. *ResWM: Residual-Action World Model for Visual RL.* arXiv preprint, 2026. arXiv:2603.11110. https://arxiv.org/abs/2603.11110
- What it does: It re-parameterises the control variable as an increment over the previous action, inside a Dreamer-style model.
- Residual location: the action, not the state.
- Relation: Different idea, listed so the name is not confused with mine.
- Verified: abstract, https://arxiv.org/abs/2603.11110

## B. Gradients through learned models and planning by gradient descent

### B1. Gradient planning in latent world models (closest)

**agrawal2025traintest.** Rohun Agrawal, Nimit Kalra, Arjun Parthasarathy, Yann LeCun, Oumayma Bounou, Pavel Izmailov, Micah Goldblum. *Closing the Train-Test Gap in World Models for Gradient-Based Planning.* arXiv preprint, 2025. arXiv:2512.09929. https://arxiv.org/abs/2512.09929
- What it does: It names two failure modes of gradient-based planning. First, GD reaches latent states outside the training data. Second, the action landscape has poor local minima and flat regions. It fixes both by fine-tuning the world model on planner-made and adversarial trajectories. GD then matches or beats CEM at 10% of the time.
- Relation: Closest prior on making GD planning work with JEPA-style models. It changes the training data; I change the predictor's form. Its two failure modes match my two parts (overshoot off data; fading gradient).
- Verified: abstract and full text, https://arxiv.org/html/2512.09929

**psenka2026grasp.** Michael Psenka, Michael Rabbat, Aditi Krishnapriyan, Yann LeCun, Amir Bar. *Parallel Stochastic Gradient-Based Planning for World Models.* arXiv preprint, 2026. arXiv:2602.00475. https://arxiv.org/abs/2602.00475
- What it does: GRASP treats intermediate states as free variables with soft dynamics constraints, so it optimises time steps in parallel. It adds noise to the states. It stops gradients through the model's state inputs and keeps only action-input gradients, because state Jacobians in vision models are brittle.
- Relation: Contrast. GRASP removes the state-gradient path; my residual predictor makes that path well-conditioned and relies on it.
- Verified: abstract and full text, https://arxiv.org/html/2602.00475

**jyothir2023gbp.** Jyothir S V, Siddhartha Jalagam, Yann LeCun, Vlad Sobal. *Gradient-based Planning with World Models.* arXiv preprint, 2023. arXiv:2312.17227. https://arxiv.org/abs/2312.17227
- What it does: It compares gradient-based MPC through a learned world model with CEM, MPPI and policies. In a sample-efficient setting it is on par or better on most tasks. A hybrid with a policy network does best.
- Relation: Background for GD planning in world models.
- Verified: abstract and full text, https://arxiv.org/html/2312.17227

**bharadhwaj2020cemgd.** Homanga Bharadhwaj, Kevin Xie, Florian Shkurti. *Model-Predictive Control via Cross-Entropy and Gradient-Based Optimization.* L4DC 2020. arXiv:2004.08763. https://arxiv.org/abs/2004.08763
- What it does: It interleaves CEM with gradient steps on the action sequences. This converges faster than CEM, avoids local minima, and scales to high-dimensional actions.
- Relation: Background. It treats GD's weakness as local optima, not as gradient fading through the model.
- Verified: abstract and full text, https://arxiv.org/html/2004.08763

**henaff2017planning.** Mikael Henaff, William F. Whitney, Yann LeCun. *Model-Based Planning with Discrete and Continuous Actions.* arXiv preprint, 2017. arXiv:1705.07177. https://arxiv.org/abs/1705.07177
- What it does: It plans by gradient descent through a learned differentiable forward model. It extends this to discrete actions.
- Relation: An early source of GD planning through learned models.
- Verified: abstract, https://arxiv.org/abs/1705.07177

**srinivas2018upn.** Aravind Srinivas, Allan Jabri, Pieter Abbeel, Sergey Levine, Chelsea Finn. *Universal Planning Networks.* arXiv preprint, 2018. arXiv:1804.00645. https://arxiv.org/abs/1804.00645
- What it does: UPN unrolls a latent forward model and finds plans by gradient descent inside a goal-directed policy. It trains the latent space end to end through that planner.
- Relation: Background. GD planning in a learned latent space.
- Verified: abstract, https://arxiv.org/abs/1804.00645

**amos2018diffmpc.** Brandon Amos, Ivan Dario Jimenez Rodriguez, Jacob Sacks, Byron Boots, J. Zico Kolter. *Differentiable MPC for End-to-end Planning and Control.* NeurIPS 2018. arXiv:1810.13400. https://arxiv.org/abs/1810.13400
- What it does: It differentiates through MPC using the KKT conditions of a convex approximation. MPC becomes a differentiable policy class.
- Relation: Background for training through a planner.
- Verified: abstract, https://arxiv.org/abs/1810.13400

### B2. Vanishing, exploding and chaotic gradients through rollouts

**parmas2018pipps.** Paavo Parmas, Carl Edward Rasmussen, Jan Peters, Kenji Doya. *PIPPS: Flexible Model-Based Policy Search Robust to the Curse of Chaos.* ICML 2018. arXiv:1902.01240. https://arxiv.org/abs/1902.01240
- What it does: It argues that exploding gradients in model-based policy search come from chaos-like long chains of computation, not only numerics. It proposes likelihood-ratio and total-propagation gradient estimators.
- Relation: Background. It concerns gradients that explode; my plain predictor shows gradients that fade.
- Verified: abstract and full text, https://arxiv.org/html/1902.01240

**metz2021gradients.** Luke Metz, C. Daniel Freeman, Samuel S. Schoenholz, Tal Kachman. *Gradients are Not All You Need.* arXiv preprint, 2021. arXiv:2111.05803. https://arxiv.org/abs/2111.05803
- What it does: It traces a chaos-based failure of differentiable programs to the spectrum of the recurrent Jacobian. It covers RNNs, physics simulation and learned optimisers. It reviews fixes such as truncation and clipping.
- Relation: Support. Gradient quality through an unrolled map is set by the Jacobian spectrum. I measure that spectrum's effect as forward share.
- Verified: abstract and full text, https://arxiv.org/html/2111.05803

**suh2022differentiable.** H. J. Terry Suh, Max Simchowitz, Kaiqing Zhang, Russ Tedrake. *Do Differentiable Simulators Give Better Policy Gradients?* ICML 2022. arXiv:2202.00817. https://arxiv.org/abs/2202.00817
- What it does: It compares first-order and zeroth-order gradient estimates on physical systems. It shows when first-order gradients are biased or high-variance, for example near stiffness and discontinuities.
- Relation: Background on when gradients through dynamics mislead.
- Verified: abstract, https://arxiv.org/abs/2202.00817

**xu2022shac.** Jie Xu, Viktor Makoviychuk, Yashraj Narang, Fabio Ramos, Wojciech Matusik, Animesh Garg, Miles Macklin. *Accelerated Policy Learning with Parallel Differentiable Simulation.* ICLR (year not stated on the arXiv page). arXiv:2204.07137. https://arxiv.org/abs/2204.07137
- What it does: SHAC learns policies through a differentiable simulator. It truncates the learning window to avoid exploding and vanishing gradients and uses a smooth critic.
- Relation: Background. Short horizons are the usual remedy for bad rollout gradients.
- Verified: abstract, https://arxiv.org/abs/2204.07137

**fang2024unraveling.** Qiaoyi Fang, Weiyu Du, Hang Wang, Junshan Zhang. *Towards Unraveling and Improving Generalization in World Models.* arXiv preprint, 2024. arXiv:2501.00195. https://arxiv.org/abs/2501.00195
- What it does: It models world-model learning as a stochastic differential equation. It studies how latent errors affect robustness, and proposes Jacobian regularisation.
- Relation: Background. Jacobian control in world models, aimed at rollout error rather than planning gradients.
- Verified: abstract and full text, https://arxiv.org/html/2501.00195

**pascanu2013difficulty.** Razvan Pascanu, Tomas Mikolov, Yoshua Bengio. *On the difficulty of training Recurrent Neural Networks.* arXiv preprint, 2012. arXiv:1211.5063. https://arxiv.org/abs/1211.5063
- What it does: It analyses vanishing and exploding gradients in RNNs from analytic, geometric and dynamical views. It proposes gradient-norm clipping and a soft constraint for vanishing gradients.
- Relation: Analogy. Planning gradients through an unrolled predictor have the same structure as backpropagation through time.
- Verified: abstract, https://arxiv.org/abs/1211.5063

**saxe2014exact.** Andrew M. Saxe, James L. McClelland, Surya Ganguli. *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks.* Submitted to ICLR 2014. arXiv:1312.6120. https://arxiv.org/abs/1312.6120
- What it does: It solves learning dynamics in deep linear networks. It shows that orthogonal initialisation gives depth-independent learning speed (dynamical isometry).
- Relation: Analogy. Singular values near 1 keep a signal through depth; the identity path gives this in my predictor.
- Verified: abstract, https://arxiv.org/abs/1312.6120

### B3. Identity paths as gradient highways (the analogy)

**he2016identity.** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. *Identity Mappings in Deep Residual Networks.* ECCV 2016. arXiv:1603.05027. https://arxiv.org/abs/1603.05027
- What it does: It shows that with identity skips, forward and backward signals pass directly from any block to any other block.
- Relation: This is the exact analogy for my causal test. Unrolling my residual predictor over the plan makes a ResNet in time, and cutting the identity path removes the direct gradient route.
- Verified: abstract, https://arxiv.org/abs/1603.05027

**he2016resnet.** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. *Deep Residual Learning for Image Recognition.* arXiv preprint, 2015. arXiv:1512.03385. https://arxiv.org/abs/1512.03385
- What it does: It reformulates layers to learn residual functions with reference to their inputs. This eases the training of very deep networks.
- Relation: Analogy, as above.
- Verified: abstract, https://arxiv.org/abs/1512.03385

**srivastava2015highway.** Rupesh Kumar Srivastava, Klaus Greff, Jürgen Schmidhuber. *Highway Networks.* ICML 2015 Deep Learning Workshop. arXiv:1505.00387. https://arxiv.org/abs/1505.00387
- What it does: Gated skip connections let information flow across many layers, so very deep networks train with plain gradient descent.
- Relation: Analogy. A gated skip is the soft version of my fixed identity, like the GRU in PlaNet.
- Verified: abstract, https://arxiv.org/abs/1505.00387

**hochreiter1997lstm.** Sepp Hochreiter, Jürgen Schmidhuber. *Long Short-Term Memory.* Neural Computation 9(8):1735–1780, 1997. DOI 10.1162/neco.1997.9.8.1735.
- What it does: It traces slow learning over long time lags to decaying error backflow. It introduces LSTM, which keeps constant error flow through "constant error carousels" with gates.
- Relation: Analogy. The constant error carousel is an identity path in time, which is what the residual predictor adds to my plans.
- Verified: Crossref DOI record with abstract, https://api.crossref.org/works/10.1162/neco.1997.9.8.1735 (the publisher page refused automated access).

**balduzzi2017shattered.** David Balduzzi, Marcus Frean, Lennox Leary, JP Lewis, Kurt Wan-Duo Ma, Brian McWilliams. *The Shattered Gradients Problem: If resnets are the answer, then what is the question?* ICML 2017. arXiv:1702.08591. https://arxiv.org/abs/1702.08591
- What it does: It shows that gradients in deep plain networks look like white noise with depth ("shattered"), while skip connections keep them correlated.
- Relation: Analogy. It gives a second reason, besides scale, why an identity path keeps a useful gradient over a long plan.
- Verified: abstract, https://arxiv.org/abs/1702.08591

## C. Model exploitation and planning into regions the model never saw

### C1. Closest: action-space and bounding fixes in JEPA planning

**coddou2026skilljepa.** Tomás Couso Coddou, Christ Devia, Rex G. Liu, Rodrigo Toro Icarte. *Skill-JEPA: Learning Planner-Aligned Action Spaces for World Models.* arXiv preprint, 2026. arXiv:2611.26825. https://arxiv.org/abs/2611.26825
- What it does: Planners draw Gaussian candidates, but the model saw only structured, state-dependent actions. Skill-JEPA trains a state-conditioned VAE whose Gaussian prior matches the planner's draw. Success on goals 80 steps away rises from 42% to 62% on average.
- Relation: Closest prior on "the planner queries the model where it was not trained". It fixes the action space; I fix the predictor's response to oversized actions. It also covers Project 2's long-distance failures.
- Verified: abstract and full text, https://arxiv.org/html/2611.26825

**seo2026acid.** Gawon Seo, Dongwon Kim, Suha Kwak. *ACID: Action Consistency via Inverse Dynamics for Planning with World Models.* arXiv preprint, 2026. arXiv:2607.02403. https://arxiv.org/abs/2607.02403
- What it does: It adds an inverse-dynamics check to the planning cost. The action inferred from a predicted transition should match the action that produced it. This penalises predicted moves that the environment cannot realise.
- Relation: Close in spirit to the model exploitation that I study, as it detects impossible imagined moves at plan time. I remove a cause of them in the predictor.
- Verified: abstract and full text, https://arxiv.org/html/2607.02403

**zhang2026hwm** (above). Its 2–98% quantile clipping of latent macro-actions is the bound I use. The box limits each coordinate but not what the predictor does inside it.

**li2021latentaction.** Tianyu Li, Roberto Calandra, Deepak Pathak, Yuandong Tian, Franziska Meier, Akshara Rai. *Planning in Learned Latent Action Spaces for Generalizable Legged Locomotion.* IEEE RA-L. arXiv:2008.11867. https://arxiv.org/abs/2008.11867
- What it does: It jointly learns a low-level controller and a high-level latent action space, and plans in that latent action space with a learned model.
- Relation: Background for planning over learned latent actions.
- Verified: abstract, https://arxiv.org/abs/2008.11867

**zhou2020plas.** Wenxuan Zhou, Sujay Bajracharya, David Held. *PLAS: Latent Action Space for Offline Reinforcement Learning.* arXiv preprint, 2020. arXiv:2011.07213. https://arxiv.org/abs/2011.07213
- What it does: It learns a policy in the latent space of an action VAE, which keeps chosen actions within the data's support.
- Relation: Background. Bounding actions to the data's support, as the percentile box does.
- Verified: abstract, https://arxiv.org/abs/2011.07213

### C2. Optimisers exploit model errors

**boney2019regularizing.** Rinu Boney, Norman Di Palo, Mathias Berglund, Alexander Ilin, Juho Kannala, Antti Rasmus, Harri Valpola. *Regularizing Trajectory Optimization with Denoising Autoencoders.* NeurIPS 2019. arXiv:1903.11981. https://arxiv.org/abs/1903.11981
- What it does: Trajectory optimisation on a learned model tends to exploit its inaccuracies. It adds a density penalty from a denoising autoencoder trained on the same trajectories.
- Relation: Direct prior for "the planner believes impossible moves". It penalises unfamiliar trajectories instead of changing the predictor.
- Verified: abstract, https://arxiv.org/abs/1903.11981

**trabucco2021coms.** Brandon Trabucco, Aviral Kumar, Xinyang Geng, Sergey Levine. *Conservative Objective Models for Effective Offline Model-Based Optimization.* ICML 2021. arXiv:2107.06882. https://arxiv.org/abs/2107.06882
- What it does: Gradient ascent on a learned objective finds inputs where the model is wrongly optimistic. COMs trains the model to be conservative on such adversarial inputs.
- Relation: Analogy. Gradient search over a learned model finds its errors, as gradient planning finds overshooting moves.
- Verified: abstract, https://arxiv.org/abs/2107.06882

**kurutach2018metrpo.** Thanard Kurutach, Ignasi Clavera, Yan Duan, Aviv Tamar, Pieter Abbeel. *Model-Ensemble Trust-Region Policy Optimization.* arXiv preprint, 2018. arXiv:1802.10592. https://arxiv.org/abs/1802.10592
- What it does: It uses a model ensemble to regularise policy learning, because model-based methods tend to exploit regions with little data.
- Relation: Background on model exploitation.
- Verified: abstract, https://arxiv.org/abs/1802.10592

**yu2020mopo.** Tianhe Yu, Garrett Thomas, Lantao Yu, Stefano Ermon, James Zou, Sergey Levine, Chelsea Finn, Tengyu Ma. *MOPO: Model-based Offline Policy Optimization.* NeurIPS 2020. arXiv:2005.13239. https://arxiv.org/abs/2005.13239
- What it does: It penalises rewards by the model's uncertainty, so the policy stays where the model is reliable.
- Relation: Background. An uncertainty penalty rather than a change in the predictor.
- Verified: abstract, https://arxiv.org/abs/2005.13239

**kidambi2020morel.** Rahul Kidambi, Aravind Rajeswaran, Praneeth Netrapalli, Thorsten Joachims. *MOReL: Model-Based Offline Reinforcement Learning.* NeurIPS 2020. arXiv:2005.05951. https://arxiv.org/abs/2005.05951
- What it does: It builds a pessimistic MDP that halts with a penalty in states where the model is unknown.
- Relation: Background, same family as MOPO.
- Verified: abstract, https://arxiv.org/abs/2005.05951

**aminmansour2024hallucination.** Farzane Aminmansour, Taher Jafferjee, Ehsan Imani, Erin Talvitie, Michael Bowling, Martha White. *Mitigating Value Hallucination in Dyna Planning via Multistep Predecessor Models.* JAIR 2024. arXiv:2006.04363. https://arxiv.org/abs/2006.04363
- What it does: Dyna agents can bootstrap from values of states that the model made up ("hallucinated values"). Multistep predecessor models reduce this.
- Relation: Background for the word "hallucination" in model-based planning.
- Verified: abstract, https://arxiv.org/abs/2006.04363

**wang2026adajepa.** Ying Wang, Oumayma Bounou, Yann LeCun, Mengye Ren. *AdaJEPA: An Adaptive Latent World Model.* arXiv preprint, 2026. arXiv:2606.32026. https://arxiv.org/abs/2606.32026
- What it does: It adapts the JEPA world model at test time inside MPC, using each observed transition as a training signal.
- Relation: Background. Inaccurate predictions break planning, and the fix here is online adaptation.
- Verified: abstract, https://arxiv.org/abs/2606.32026

**you2026predictability** (A4) also belongs here.

## What is new in Project 1, and what is not

What is not new:
- Residual next-latent prediction for JEPA planning is not new. CTWM uses ẑ' = z + T(z, a) and compares it with a direct predictor on Reacher, Cube, Two-Room and Push-T. Its gains are small and mixed per environment under SIGReg.
- Delta targets in state space are the default in model-based RL (PILCO, Nagabandi et al., PETS). Nagabandi et al. already give the "states are too similar" reason.
- Residual against direct prediction was compared for long rollouts in state space (Lambert et al. 2022), with mixed results.
- The identity-path argument for gradients is the ResNet and LSTM argument.
- That gradient planning fails off the data and in flat landscapes is known (Agrawal et al. 2025; Terver et al. 2025).

What I think is new:
- I apply the residual form at both levels of a hierarchical JEPA, over learned latent macro-actions, with gradient-descent planning. I test six environments, including AntMaze and Scene, which CTWM does not test.
- I give a planning account, not a geometry account. I measure how much of a change to an imagined state survives one step (forward share 0.12–0.65 against 0.75–0.99). I link that to the gradient fading over the plan.
- I show the overshoot under scaled latent actions (up to 2.6x at 4x). This is a predictor-side cause of impossible moves inside the percentile box.
- I test the causes directly: I cut the identity gradient path, and I snap imagined states to real ones. I found no prior paper that runs these tests.
- My account goes against one prior reading. Terver et al. treat the identity term in residual blocks as a cause of error growth. In my measurements the state-level identity path is what keeps the search gradient alive.

---

# Project 2 (DL course): the length loss ("long-range pessimism")

My change: I train the high level on variable-length segments (lengths 1–3) with the length as an input, instead of one fixed stride. My account:
1. Far from the goal, the plain planner's score cannot tell good moves from bad ones.
2. The length loss separates lengths in the stored set of latent actions.
3. This widens the search's start distribution and its percentile box.
4. Plans then make bigger moves and compose over long range, including goals farther than any training trajectory.

## D. Temporal abstraction with variable durations

### D1. Closest: variable-length prediction in latent world models

**zhang2026hwm** (base papers). HWM already trains its high level on segments of random length on Franka and Push-T. The macro-action encoder sees a variable-length chunk, so length is implicit in the code. It does not give the length as a separate input. Its buffer and 2–98% clipping are the mechanism my account acts on.
- Relation: Closest prior. Variable-length high-level segments are not new. What I add is the explicit length input, a hierarchy of distinct latent spaces, and the account through the stored latent-action set.

**du2026vlwm.** Tianqi Du, Qi Zhang, Yifei Wang, Yisen Wang. *Beyond the Next Step: Variable-Length Latent World Models for Long-Horizon Planning.* arXiv preprint, 2026. arXiv:2606.21775. https://arxiv.org/abs/2606.21775
- What it does: VLWM trains one predictor to forecast the latent at t+k from a variable-length segment of action tokens. It uses a curriculum that grows k. At plan time it replaces long rollouts with a few variable-length jumps, using CEM. It beats LeWM at goal offsets of 25 to 100 steps on PushT, Cube and TwoRoom.
- A point I checked: the authors say next-step prediction can often be solved by near-identity maps. That is the regime my residual predictor builds in.
- Relation: Very close prior on a flat model. It varies the length of raw action sequences. I vary the length of high-level segments over latent macro-actions, and I explain the gain through the planner's search box, not through compounding error.
- Verified: abstract and full text, https://arxiv.org/html/2606.21775

**li2026dpwm.** Xinyi Li, Zaishuo Xia, Chenjie Hao, Yubei Chen. *Beyond Myopic World Models: Long-Horizon End-to-End Training for Direct Future Prediction.* arXiv preprint, 2026. arXiv:2608.07420. https://arxiv.org/abs/2608.07420
- What it does: DPWM compresses an action sequence of any length into one embedding. It predicts the endpoint in one forward pass and trains on the endpoint error. Recurrent baselines improve too when trained on the same objective.
- Relation: Related. Arbitrary-length jumps help long-range prediction. It evaluates prediction, not hierarchical planning.
- Verified: abstract and full text, https://arxiv.org/html/2608.07420

**lambert2020trajectory.** Nathan O. Lambert, Albert Wilcox, Howard Zhang, Kristofer S. J. Pister, Roberto Calandra. *Learning Accurate Long-term Dynamics for Model-based Reinforcement Learning.* arXiv preprint, 2020. arXiv:2012.09156. https://arxiv.org/abs/2012.09156
- What it does: Its trajectory-based model takes an initial state, a future time index and control parameters. It predicts the state at that time directly. Long-term predictions are more accurate than with one-step models.
- Relation: Prior for "duration as an input" in a dynamics model, in state space.
- Verified: abstract and full text, https://arxiv.org/html/2012.09156

**luo2026onesteptrap.** Haomin Luo, Ersha Li. *Escaping the One-Step Trap: Temporal Shortcuts and Stopped-Option Semigroups for Jumpy World Models.* arXiv preprint, 2026. arXiv:2611.38266. https://arxiv.org/abs/2611.38266
- What it does: Its jumpy world models predict an option's multi-step outcome in one evaluation and compose jumps (h + h → 2h). Across many models it finds that shortcuts help by making subgoals reachable, more than by jump length.
- Relation: Related. Composition of jumps over time, which my long-range composition result also relies on.
- Verified: abstract, https://arxiv.org/abs/2611.38266

**farebrother2026jumpy.** Jesse Farebrother, Matteo Pirotta, Andrea Tirinzoni, Marc G. Bellemare, Alessandro Lazaric, Ahmed Touati. *Compositional Planning with Jumpy World Models.* arXiv preprint, 2026. arXiv:2602.19634. https://arxiv.org/abs/2602.19634
- What it does: It learns jumpy models of the state occupancy of pre-trained policies over several timescales. A consistency loss aligns timescales. Planning over sequences of policies beats planning with primitive actions on long-horizon tasks.
- Relation: Related. Composition over variable timescales, with policies instead of latent actions.
- Verified: abstract, https://arxiv.org/abs/2602.19634

**zhou2026idwm.** Gaoyue Zhou, Yvonne Wu, Zichen Jeff Cui, Nicolas Ballas, Mido Assran, Lerrel Pinto, Yann LeCun. *Hierarchical World Models with Implicit Dynamics.* arXiv preprint, 2026. arXiv:2610.42146. https://arxiv.org/abs/2610.42146
- What it does: ID-WM uses a high-level diffusion model that samples feasible state transitions. A low-level world model acts as an inverse-dynamics solver. It argues that rigid macro-actions are brittle, and it searches the diffusion noise space instead.
- Relation: Contrast. It drops macro-actions; I keep them and change how they are trained.
- Verified: abstract and full text, https://arxiv.org/html/2610.42146

**li2026warpjepa.** Junjie Li, Zhaojiacheng Zhou, Kaixiang Wang, Zihan Wang, QingSong Zhao, Jiong Lou, Jie Li. *WARP-JEPA: World-Model-in-the-Loop Amortized Rollout Planning for Frozen Hierarchical Joint-Embedding Predictive Architectures.* arXiv preprint, 2026. arXiv:2611.10806. https://arxiv.org/abs/2611.10806
- What it does: It replaces H-JEPA's test-time gradient descent with learned trajectory proposers on frozen models. Low predicted costs do not always mean success. It reports up to 33.3 points higher success and large speed-ups.
- Relation: Related work on the same base. It changes the planner; I change the high level's training.
- Verified: abstract and full text, https://arxiv.org/html/2611.10806

**masip2026ffjepa.** Sergi Masip, Jonathan Swinnen, Yurui Du, Renaud Detry, Tinne Tuytelaars. *FF-JEPA: Action-Free Task-Conditioned Subgoal Learning for Long-Horizon Planning with Latent World Models.* arXiv preprint, 2026. arXiv:2606.09311. https://arxiv.org/abs/2606.09311
- What it does: A subgoal predictor trained on action-free demonstrations proposes the next latent subgoal. A frozen world model plans to it with MPC.
- Relation: Background on long-horizon JEPA planning.
- Verified: abstract and full text, https://arxiv.org/html/2606.09311

**fu2026lewam.** Minghao Fu, Tavis Siebert, Eryk Halicki, Randall Balestriero. *LeWAM: End-to-End World and Action Modeling with JEPAs.* arXiv preprint, 2026. arXiv:2610.12818. https://arxiv.org/abs/2610.12818
- What it does: It trains next-latent prediction jointly with action flow matching. The planner evaluates sampled actions from the learned policy. It reports large gains on contact-rich and long-horizon tasks. Its predictor uses a fixed dynamics stride of K = 5 raw steps.
- Relation: Background. It improves long-horizon planning through better proposals, not through variable lengths.
- Verified: abstract and full text, https://arxiv.org/html/2610.12818

### D2. Variable durations in earlier temporal-abstraction work

**sutton1999options.** Richard S. Sutton, Doina Precup, Satinder Singh. *Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning.* Artificial Intelligence 112(1–2):181–211, 1999. DOI 10.1016/S0004-3702(99)00052-1.
- What it does: It defines options, courses of action that last a variable period of time. It links them to semi-MDPs.
- Relation: The formal basis for macro-actions of variable duration.
- Verified: Crossref DOI record and the authors' PDF (http://incompleteideas.net/papers/SPS-aij.pdf), first pages.

**neitz2018asi.** Alexander Neitz, Giambattista Parascandolo, Stefan Bauer, Bernhard Schölkopf. *Adaptive Skip Intervals: Temporal Abstraction for Recurrent Dynamical Models.* arXiv preprint, 2018. arXiv:1808.04768. https://arxiv.org/abs/1808.04768
- What it does: A recurrent dynamics model chooses its own prediction interval. It skips to easy-to-predict future states, which improves accuracy and efficiency.
- Relation: Prior for learned variable jumps in a dynamics model. It picks the length; I train on several lengths and give the length as input.
- Verified: abstract and full text, https://arxiv.org/html/1808.04768

**jayaraman2019tap.** Dinesh Jayaraman, Frederik Ebert, Alexei A. Efros, Sergey Levine. *Time-Agnostic Prediction: Predicting Predictable Video Frames.* arXiv preprint, 2018. arXiv:1808.07784. https://arxiv.org/abs/1808.07784
- What it does: It frees video prediction from fixed time intervals. The predictor finds "bottleneck" frames whenever they occur, and these act as subgoals.
- Relation: Prior for predicting at a free rather than fixed offset.
- Verified: abstract and full text, https://arxiv.org/html/1808.07784

**pertsch2020keyin.** Karl Pertsch, Oleh Rybkin, Jingyun Yang, Shenghao Zhou, Konstantinos G. Derpanis, Kostas Daniilidis, Joseph Lim, Andrew Jaegle. *Keyframing the Future: Keyframe Discovery for Visual Prediction and Planning.* L4DC 2020. arXiv:1904.05869. https://arxiv.org/abs/1904.05869
- What it does: It discovers keyframes and the times at which they occur, and uses them for prediction and planning.
- Relation: Prior for predicting both a state and its time offset.
- Verified: abstract and full text, https://arxiv.org/html/1904.05869

**kipf2019compile.** Thomas Kipf, Yujia Li, Hanjun Dai, Vinicius Zambaldi, Alvaro Sanchez-Gonzalez, Edward Grefenstette, Pushmeet Kohli, Peter Battaglia. *CompILE: Compositional Imitation Learning and Execution.* ICML 2019. arXiv:1812.01483. https://arxiv.org/abs/1812.01483
- What it does: It segments demonstrations into reusable, variable-length latent codes and re-composes them for new tasks.
- Relation: Prior for variable-length latent action codes.
- Verified: abstract, https://arxiv.org/abs/1812.01483

**mishra2017segment.** Nikhil Mishra, Pieter Abbeel, Igor Mordatch. *Prediction and Control with Temporal Segment Models.* ICML 2017. arXiv:1703.04070. https://arxiv.org/abs/1703.04070
- What it does: It models distributions over segments of future states, conditioned on planned action segments. A latent prior over action segments keeps optimisation where the model is valid. It plans by differentiable trajectory optimisation.
- Relation: Prior for segment-level models with latent action priors and gradient planning.
- Verified: abstract, https://arxiv.org/abs/1703.04070

**pertsch2020gcp.** Karl Pertsch, Oleh Rybkin, Frederik Ebert, Chelsea Finn, Dinesh Jayaraman, Sergey Levine. *Long-Horizon Visual Planning with Goal-Conditioned Hierarchical Predictors.* arXiv preprint, 2020. arXiv:2006.13205. https://arxiv.org/abs/2006.13205
- What it does: It predicts a coarse plan to the goal first and fills in details recursively, in image space.
- Relation: Background for coarse-to-fine long-horizon planning.
- Verified: abstract and full text, https://arxiv.org/html/2006.13205

**kim2019vta.** Taesup Kim, Sungjin Ahn, Yoshua Bengio. *Variational Temporal Abstraction.* NeurIPS 2019. arXiv:1910.00775. https://arxiv.org/abs/1910.00775
- What it does: A hierarchical recurrent state-space model infers temporal boundaries and supports "jumpy imagination".
- Relation: Prior for learned, variable segment boundaries in world models.
- Verified: abstract, https://arxiv.org/abs/1910.00775

**saxena2021cwvae.** Vaibhav Saxena, Jimmy Ba, Danijar Hafner. *Clockwork Variational Autoencoders.* arXiv preprint, 2021. arXiv:2102.09532. https://arxiv.org/abs/2102.09532
- What it does: A hierarchy of latent sequences ticks at fixed, slower rates for long-term video prediction.
- Relation: Contrast. Fixed strides per level, like the baseline I replace.
- Verified: abstract, https://arxiv.org/abs/2102.09532

**hafner2022director.** Danijar Hafner, Kuang-Huei Lee, Ian Fischer, Pieter Abbeel. *Deep Hierarchical Planning from Pixels.* arXiv preprint, 2022. arXiv:2206.04114. https://arxiv.org/abs/2206.04114
- What it does: Director learns a manager that picks latent goals and a worker that reaches them, inside a world model and from reward.
- Relation: Background. A reward-driven hierarchy with a fixed goal interval.
- Verified: abstract, https://arxiv.org/abs/2206.04114

**shi2022skimo.** Lucy Xiaoyang Shi, Joseph J. Lim, Youngwoon Lee. *Skill-based Model-based Reinforcement Learning.* CoRL 2022. arXiv:2207.07560. https://arxiv.org/abs/2207.07560
- What it does: SkiMo learns a skill dynamics model and plans over skills instead of primitive actions.
- Relation: Background for skill-level models.
- Verified: abstract, https://arxiv.org/abs/2207.07560

**xie2021lsp.** Kevin Xie, Homanga Bharadhwaj, Danijar Hafner, Animesh Garg, Florian Shkurti. *Latent Skill Planning for Exploration and Transfer.* ICLR 2021. arXiv:2011.13897. https://arxiv.org/abs/2011.13897
- What it does: It plans over latent skills inside a learned world model and transfers them to new tasks.
- Relation: Background.
- Verified: abstract, https://arxiv.org/abs/2011.13897

**pertsch2020spirl.** Karl Pertsch, Youngwoon Lee, Joseph J. Lim. *Accelerating Reinforcement Learning with Learned Skill Priors.* CoRL 2020. arXiv:2010.11944. https://arxiv.org/abs/2010.11944
- What it does: It learns a skill embedding and a skill prior from offline data and uses the prior to guide RL.
- Relation: Background for latent skills with priors.
- Verified: abstract, https://arxiv.org/abs/2010.11944

**ajay2021opal.** Anurag Ajay, Aviral Kumar, Pulkit Agrawal, Sergey Levine, Ofir Nachum. *OPAL: Offline Primitive Discovery for Accelerating Offline Reinforcement Learning.* arXiv preprint, 2020. arXiv:2010.13611. https://arxiv.org/abs/2010.13611
- What it does: It extracts temporally extended primitives from offline data and uses them in offline RL.
- Relation: Background.
- Verified: abstract, https://arxiv.org/abs/2010.13611

**jiang2022love.** Yiding Jiang, Evan Zheran Liu, Benjamin Eysenbach, Zico Kolter, Chelsea Finn. *Learning Options via Compression.* NeurIPS 2022. arXiv:2212.04590. https://arxiv.org/abs/2212.04590
- What it does: It adds a description-length term to skill learning so that skills are few and reusable, with variable lengths.
- Relation: Background for variable-length skills.
- Verified: abstract, https://arxiv.org/abs/2212.04590

**zheng2024prise.** Ruijie Zheng, Ching-An Cheng, Hal Daumé, Furong Huang, Andrey Kolobov. *PRISE: LLM-Style Sequence Compression for Learning Temporal Action Abstractions in Control.* ICML 2024. arXiv:2402.10450. https://arxiv.org/abs/2402.10450
- What it does: It applies byte-pair encoding to quantised actions to get variable-length action primitives.
- Relation: Background for variable-length action abstractions.
- Verified: abstract, https://arxiv.org/abs/2402.10450

**jiang2023tap.** Zhengyao Jiang, Tianjun Zhang, Michael Janner, Yueying Li, Tim Rocktäschel, Edward Grefenstette, Yuandong Tian. *Efficient Planning in a Compact Latent Action Space.* ICLR 2023. arXiv:2208.10291. https://arxiv.org/abs/2208.10291
- What it does: It learns state-conditioned VQ-VAE codes for trajectory chunks and plans by searching over these discrete latent actions.
- Relation: Background for planning over learned latent action codes.
- Verified: abstract, https://arxiv.org/abs/2208.10291

### D3. Horizon as an input, and temporal distances

**pong2018tdm.** Vitchyr Pong, Shixiang Gu, Murtaza Dalal, Sergey Levine. *Temporal Difference Models: Model-Free Deep RL for Model-Based Control.* ICLR 2018. arXiv:1802.09081. https://arxiv.org/abs/1802.09081
- What it does: It learns goal-conditioned value functions that take the remaining horizon as an input. These act as implicit multi-step models for control.
- Relation: Prior for conditioning on a horizon length.
- Verified: abstract, https://arxiv.org/abs/1802.09081

**janner2020gamma.** Michael Janner, Igor Mordatch, Sergey Levine. *Generative Temporal Difference Learning for Infinite-Horizon Prediction.* NeurIPS 2020. arXiv:2010.14496. https://arxiv.org/abs/2010.14496
- What it does: The γ-model predicts a discounted distribution over future states, trained by a generative form of TD learning.
- Relation: Background for prediction over many horizons at once.
- Verified: abstract, https://arxiv.org/abs/2010.14496

**park2023hiql.** Seohong Park, Dibya Ghosh, Benjamin Eysenbach, Sergey Levine. *HIQL: Offline Goal-Conditioned RL with Latent States as Actions.* NeurIPS 2023. arXiv:2307.11949. https://arxiv.org/abs/2307.11949
- What it does: It notes that value estimates for faraway goals are hard to get right. It splits control into a high-level policy that outputs latent subgoals and a low-level policy that reaches them.
- Relation: Support for part 1 of my account: a goal-distance signal is poor far from the goal.
- Verified: abstract and full text, https://arxiv.org/html/2307.11949

**destrade2025valueguided.** Matthieu Destrade, Oumayma Bounou, Quentin Le Lidec, Jean Ponce, Yann LeCun. *Value-guided action planning with JEPA world models.* arXiv preprint, 2025. arXiv:2601.00844. https://arxiv.org/abs/2601.00844
- What it does: It shapes the JEPA latent space so that a distance between embeddings approximates the negative goal-conditioned value. Planning improves on simple control tasks.
- Relation: Related fix for long-range pessimism. It changes the latent distance; I change the high level's training lengths.
- Verified: abstract and full text, https://arxiv.org/html/2601.00844

**wang2023qrl.** Tongzhou Wang, Antonio Torralba, Phillip Isola, Amy Zhang. *Optimal Goal-Reaching Reinforcement Learning via Quasimetric Learning.* ICML 2023. arXiv:2304.01203. https://arxiv.org/abs/2304.01203
- What it does: QRL learns the optimal goal-reaching value as a quasimetric with a dedicated objective.
- Relation: Background for distance-shaped values over long horizons.
- Verified: abstract, https://arxiv.org/abs/2304.01203

**liu2022mrn.** Bo Liu, Yihao Feng, Qiang Liu, Peter Stone. *Metric Residual Networks for Sample Efficient Goal-Conditioned Reinforcement Learning.* arXiv preprint, 2022. arXiv:2208.08133. https://arxiv.org/abs/2208.08133
- What it does: It builds a goal-conditioned critic from a metric part and an asymmetric residual part.
- Relation: Background. A distance structure for goal reaching.
- Verified: abstract, https://arxiv.org/abs/2208.08133

**park2024hilp.** Seohong Park, Tobias Kreiman, Sergey Levine. *Foundation Policies with Hilbert Representations.* ICML 2024. arXiv:2402.15567. https://arxiv.org/abs/2402.15567
- What it does: It learns a representation whose Euclidean distances track temporal distances, and trains policies in it from offline data.
- Relation: Background for temporal-distance latents.
- Verified: abstract, https://arxiv.org/abs/2402.15567

**eysenbach2022crl.** Benjamin Eysenbach, Tianjun Zhang, Ruslan Salakhutdinov, Sergey Levine. *Contrastive Learning as Goal-Conditioned Reinforcement Learning.* NeurIPS 2022. arXiv:2206.07568. https://arxiv.org/abs/2206.07568
- What it does: It shows that contrastive representation learning can itself act as goal-conditioned RL.
- Relation: Background for temporal-distance representations.
- Verified: abstract, https://arxiv.org/abs/2206.07568

## E. Long-horizon and compositional generalisation

**myers2025horizon.** Vivek Myers, Catherine Ji, Benjamin Eysenbach. *Horizon Generalization in Reinforcement Learning.* ICLR 2025. arXiv:2501.02709. https://arxiv.org/abs/2501.02709
- What it does: It asks whether policies trained on nearby goals reach distant goals. It links this to planning invariance: a policy heading for a goal acts as if heading for a waypoint on the way. It proves this is possible under some assumptions.
- Relation: Closest conceptual prior for my "goals farther than any training trajectory" result. It is about policies, not world-model planners.
- Verified: abstract and full text, https://arxiv.org/html/2501.02709

**ghugare2024stitching.** Raj Ghugare, Matthieu Geist, Glen Berseth, Benjamin Eysenbach. *Closing the Gap between TD Learning and Supervised Learning – A Generalisation Point of View.* ICLR 2024. arXiv:2401.11237. https://arxiv.org/abs/2401.11237
- What it does: It shows that stitching is a form of combinatorial generalisation: (state, goal) pairs not seen together in training. It builds datasets that test it. Supervised-learning methods lack it, and temporal data augmentation helps.
- Relation: Defines the stitching test that my long-range composition result should be read against.
- Verified: abstract and full text, https://arxiv.org/html/2401.11237

**park2025ogbench.** Seohong Park, Kevin Frans, Benjamin Eysenbach, Sergey Levine. *OGBench: Benchmarking Offline Goal-Conditioned RL.* ICLR 2025. arXiv:2410.20092. https://arxiv.org/abs/2410.20092
- What it does: It provides offline goal-conditioned benchmarks, including "stitch" datasets of short trajectories that must be combined to solve the task. Full-RL methods like HIQL stitch better than one-step methods.
- Relation: The standard test for composing beyond training trajectories. My AntMaze and Cube tasks are related, and the stitch datasets are a natural next test.
- Verified: abstract and full text, https://arxiv.org/html/2410.20092

**park2025horizonreduction.** Seohong Park, Kevin Frans, Deepinder Mann, Benjamin Eysenbach, Aviral Kumar, Sergey Levine. *Horizon Reduction Makes RL Scalable.* NeurIPS 2025. arXiv:2506.04168. https://arxiv.org/abs/2506.04168
- What it does: It finds that long horizons block the scaling of offline RL. Horizon-reduction methods fix much of this, and it proposes SHARSA.
- Relation: Support. Shortening the effective horizon, as a high level does, matters more than more data.
- Verified: abstract and full text, https://arxiv.org/html/2506.04168

**fu2020d4rl.** Justin Fu, Aviral Kumar, Ofir Nachum, George Tucker, Sergey Levine. *D4RL: Datasets for Deep Data-Driven Reinforcement Learning.* arXiv preprint, 2020. arXiv:2004.07219. https://arxiv.org/abs/2004.07219
- What it does: It provides offline RL datasets built to test properties such as stitching, including AntMaze.
- Relation: Background for AntMaze as a stitching test.
- Verified: abstract, https://arxiv.org/abs/2004.07219

**myers2025tra.** Vivek Myers, Bill Chunyuan Zheng, Anca Dragan, Kuan Fang, Sergey Levine. *Temporal Representation Alignment: Successor Features Enable Emergent Compositionality in Robot Instruction Following.* arXiv preprint, 2025. arXiv:2502.05454. https://arxiv.org/abs/2502.05454
- What it does: It aligns representations with successor features so that compound tasks can be done by composing the steps' representations.
- Relation: Background for compositional generalisation.
- Verified: abstract, https://arxiv.org/abs/2502.05454

**luo2025compdiffuser.** Yunhao Luo, Utkarsh A. Mishra, Yilun Du, Danfei Xu. *Generative Trajectory Stitching through Diffusion Composition.* arXiv preprint, 2025. arXiv:2503.05153. https://arxiv.org/abs/2503.05153
- What it does: CompDiffuser stitches short trajectory chunks with composed diffusion models to solve tasks unlike its training data.
- Relation: Background. Composition through a generative planner, not a world model.
- Verified: abstract, https://arxiv.org/abs/2503.05153

**coddou2026skilljepa** (C1) also belongs here. It finds that planning fails more often as goals get farther, and that part of the cause is the action space.

## What is new in Project 2, and what is not

What is not new:
- Variable-length high-level segments are not new. HWM already samples random waypoint gaps on Franka and Push-T.
- Variable-length jumps in latent world models are not new. VLWM trains one predictor on variable-length action segments and plans with variable jumps. DPWM predicts endpoints of arbitrary-length action sequences.
- Giving the duration as an input is not new in state space (Lambert et al. 2020) or in value functions (Pong et al. 2018).
- Variable-duration abstraction is old (options; adaptive skip intervals; time-agnostic prediction; CompILE).
- H-JEPA itself proposes variable-duration upper levels as future work.
- That goal-distance signals are poor far from the goal is known (HIQL). Shaping latent distances to fix it is also known (Destrade et al. 2025; CTWM).

What I think is new:
- I train the upper level of a hierarchy of distinct latent spaces (H-JEPA) on lengths 1–3 with the length as an explicit input. HWM has one shared latent space and no length input. VLWM is flat.
- I give a planner-side account. The length loss separates lengths in the stored set of latent actions. That widens the HWM-style start distribution and percentile box. Plans then make bigger moves. I found no prior paper that studies the stored latent-action set as the channel.
- I name and measure "long-range pessimism": far from the goal, the plain planner's score cannot rank moves.
- I show composition to goals farther than any training trajectory with a world-model planner. Myers et al. study this for policies. I should test it on OGBench stitch datasets before calling it general.

---

## Could not verify

- LeCun, *A Path Towards Autonomous Machine Intelligence* (OpenReview, 2022), the original H-JEPA proposal. OpenReview's page and API returned a browser challenge, and the mirror I found was a 16-page excerpt. I left it out.
- Bengio, Simard, Frasconi, *Learning long-term dependencies with gradient descent is difficult*, IEEE TNN 5(2):157–166, 1994 (DOI 10.1109/72.279181). Crossref confirms the record, but I could not read the text. I cite Pascanu et al. 2013 instead.
- Deisenroth and Rasmussen, PILCO, ICML 2011. I did not read the conference paper. I cite the TPAMI journal version (arXiv:1502.02860), which I read.
- MBPO's delta target. The MBPO text does not state it, so I do not claim it.
- PDDM's and Interaction Networks' prediction targets. I read only the abstracts, so I make no claim about the targets.
- Whether PLDM, DINO-WM, LeWM or H-JEPA code adds a state-level skip. I read the papers, not the code. The papers describe direct predictors.
- THICK (Gumbsch et al., ICLR 2024) and Puppeteer, cited in H-JEPA's related work. I did not find their arXiv records in the time I had, so I left them out.

---

## Added on 8 Dec after the user's question about SVReg (closest prior work for Project 1, read at its arXiv record)

**ren2026svreg.** Mengye Ren, Ying Wang, Christopher Hoang, Yilun Kuang, Yann LeCun. *The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps.* arXiv preprint, 2026. arXiv:2611.35007. https://arxiv.org/abs/2611.35007
- What it does: SVReg (sliced variance regularization) puts a variance floor on latent projections along random directions, in place of a stop-gradient target or a distributional regulariser. Latent trajectories become smooth and latent distances track progress. SVReg can drop slowly changing, hard-to-predict factors, such as a manipulated object's pose. Slow SVReg adds a slowness term and a gated residual predictor to keep them, and has the highest planning success in the hard settings of five visual control tasks.
- Relation: Close prior work for Project 1. It already pairs a residual (gated) predictor with planning in JEPA world models; its reason is keeping slow factors, not the planning gradient. For Project 2 it is also related: its latent distances track progress, which is the opposite of long-range pessimism.
- Verified: abstract at the arXiv record (export.arxiv.org API), 8 Dec 2026. Full text not yet read: the gate's form and whether it is a state-level skip are not checked.

## Added on 9 Dec after the user asked about ResWM (each read at its arXiv record)

**wang2026reswam.** *ResWAM: Learning What Changes, Not What Stays, for World-Action Models.* arXiv preprint, 2026. arXiv:2611.19559. https://arxiv.org/abs/2611.19559
- What it does: It supervises only the feature change from the current frame to the future frame, in a frozen DINOv3 space, inside a world-action model for robot policies. The stated reason: full-future targets are dominated by copying static background. Top success on LIBERO-Plus, RoboTwin 2.0 and real-robot tasks.
- Relation: Close in form to my residual predictor (predict the change). It is a policy-learning paper with a representation reason, not a planning paper. It does not study search gradients or off-data latent actions.
- Verified: abstract at the arXiv record, 9 Dec 2026. Authors not copied here; check them before citing.

**xu2026resdreamer.** *Self-supervised Hierarchical Visual Reasoning with World Model (ResDreamer).* arXiv preprint, 2026. arXiv:2605.17537. https://arxiv.org/abs/2605.17537
- What it does: A hierarchical world model where each higher layer reconstructs the residuals of the layer below, for online RL in 3D open worlds.
- Relation: "Residual" here means between levels of a hierarchy, not next = state + change. Different idea; listed to avoid confusion.
- Verified: abstract at the arXiv record, 9 Dec 2026.

ResWM (arXiv:2603.11110), re-read on 9 Dec: residual ACTIONS (increments over the previous action) plus an encoder of differences between adjacent frames, in a Dreamer-style model; reasons are control smoothness and a smaller search space. It does not predict next = state + change, and it does not study gradient planning.
