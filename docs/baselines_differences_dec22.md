# Published Remedies: Equations, Settings and Differences from the Papers

This file extends the subsection "Published Remedies: Settings and Differences from the Papers" of the report.
This subsection is Appendix C.1 of the submitted report (`report/appendix.tex`) and Appendix G.1 of the extended report (`report/appendix_full.tex`).
It holds the equations, the full settings and every difference from the papers, which I moved out of that appendix on 22 Dec to shorten the report.
A name in square brackets is a citation key of `report/refs.bib`.

## Notation

I denote the level-2 state by $z_t$, the latent action by $u_t$, the plain predictor by $P_\theta$, the imagined states of a plan by $\hat z_t$, the goal state by $g$ and the number of steps of a level-2 plan by $T$ (2 to 12).

## AWM [agrawal2025traintest]

AWM fine-tunes a trained world model on the following objective.

$$
\min_\theta\; \mathbb{E}\Big[\max_{\|\delta_z\|_\infty\le\epsilon_z,\;\|\delta_u\|_\infty\le\epsilon_u}\big\|P_\theta(z_t+\delta_z,\,u_t+\delta_u)-z_{t+1}\big\|^2\Big]
$$

As in the paper, one signed-gradient step of size $1.25\,\epsilon$ from a uniform start in the box approximates the inner maximum, and the result is clipped to the box.
The radii are $\epsilon=\lambda\cdot\mathrm{std}$, where std denotes the mean over the windows of the first batch of the standard deviation over the entries of one window.
I use the following settings of the paper.

- Scales (the paper's Table 4, by task family): $\lambda_z=0.20$ and $\lambda_u=0.08$ in AntMaze and FourRoom, and $\lambda_z=0.05$ and $\lambda_u=0.02$ in Push-T, Cube, Scene and Reacher.
- Learning rate $10^{-5}$ with no schedule, and one epoch (two in Reacher, as in the paper's Table 4).
- The fine-tune starts from the trained plain model, and the adversarial prediction term replaces the prediction term of the loss.

My implementation differs from the paper as follows.

1. The paper perturbs frozen DINOv2 features and the action embedding of a single-level model. I perturb the output of the trainable level-2 state encoder and the 4-dimensional latent action, which is the variable that the planner searches.
2. One epoch of my trainer is 71,875 steps of 128 windows. This equals 9.9, 99.7, 51.3, 55.2 and 94.8 passes over the distinct training windows of AntMaze, FourRoom, Push-T, Cube and Scene. An epoch of the paper is one pass over its data.
3. The learning rate of $10^{-5}$ equals the rate of the base run of plain, whereas in the paper it is 1/50 of the base rate.
4. The other terms of my loss stay as in the base run, which are SIGReg on the unperturbed states and a target without a stop-gradient. The official code detaches the target.
5. The radii stay fixed after the first batch. The paper allows this form, and the official code recomputes the radii for every batch by default.
6. The optimizer settings are those of my trainer (AdamW with weight decay 0.001, gradient clipping at 1.0 and a batch of 128 windows).
7. The head of my predictor has batch normalization, which is in training mode during the perturbation step. The predictor of the paper has layer normalization only.

Note that my first fine-tunes used the cosine schedule of my trainer, whereas the official code has no schedule. I cancelled those runs before any evaluation, and every reported AWM model is trained at a constant rate.

## ACID [seo2026acid]

ACID adds a consistency cost to the cost of the planner. The level-2 planner minimizes $c=c_g+w_u\,c_u$, where $c_g$ is the goal cost of plain and

$$
c_u=\frac{1}{T}\sum_{t=0}^{T-1}\big\|u_t-G(\hat z_t,\hat z_{t+1})\big\|^2,\qquad w_u=\lambda\,\frac{\sigma_g}{\sigma_u}.
$$

$G$ denotes an inverse dynamics model, and $\sigma_g$ and $\sigma_u$ denote the standard deviations of $c_g$ and $c_u$ over the candidates of the current iteration.
I use $\lambda=0.07$, which is the paper's value for LeWM (its values for PLDM and DINO-WM are 0.1 and 0.5).
I fit $G$ on real consecutive level-2 states of the training data, with the latent actions standardized per dimension (60,000 windows, 10% of the transitions held out, 20,000 steps at a learning rate of $10^{-3}$).
The held-out error of $G$, as a share of the error of predicting the mean action, is 0.259 in AntMaze, 0.023 in FourRoom, 0.005 in Push-T, 0.007 in Cube and 0.019 in Scene.
My implementation differs from the paper as follows.

1. The paper plans with CEM. My planner is gradient descent over 100 to 800 candidates, such that the gradient of $c_u$ passes through $G$ and through the imagined states. The paper names gradient planning as compatible and does not test it.
2. The chosen plan is the candidate with the lowest cost $c$, in place of the mean of the elites of CEM.
3. $G$ is an MLP regressor. The paper trains a flow-matching transformer for 200,000 steps at $10^{-4}$ on the whole data set and samples it with one Euler step.
4. The cost acts on latent actions at the top level only, whereas the paper uses the actions of a single-level model.

## GRASP [psenka2026grasp]

GRASP optimizes the intermediate states $s_1,\dots,s_{T-1}$ together with the latent actions, with $s_0$ the current state and $s_T=g$. One step lowers the following loss, where sg denotes the stop-gradient.

$$
L=\sum_{t=0}^{T-1}\big\|P_\theta(\mathrm{sg}(s_t),u_t)-s_{t+1}\big\|^2+\gamma\sum_{t=0}^{T-1}\big\|P_\theta(\mathrm{sg}(s_t),u_t)-g\big\|^2
$$

After every step, Gaussian noise of scale $\sigma$ is added to the states. After every 50 steps, 10 steps of gradient descent on the goal cost of the full rollout update the latent actions alone.
I use the settings that the authors released for a JEPA model (their adapter for LeWM), which are the following.

- Adam with a rate of 0.1 for the states and 0.005 for the latent actions, and a rate of 0.05 in the steps on the full rollout.
- $\sigma=0.005$, $\gamma=1$, and states that start on the line from $s_0$ to $g$.
- 750 steps per planning call.

My implementation differs from the paper as follows.

1. The values of the paper's Table 2 belong to DINO-WM features (for example $\sigma=0.5$). I use the values of the authors' adapter for a JEPA model instead.
2. The authors run one plan per episode, open loop, at horizons of 10 to 80 steps. My evaluation plans again in closed loop at horizons of 2 to 12 steps, with a new start in every call.
3. The authors optimize one plan from zero actions. I optimize the 100 to 800 candidates of plain from the start of plain, and I return the candidate with the lowest goal cost under the full rollout.
4. The latent actions are clipped to the box of H-JEPA after every step. The authors use no box.
5. My first GRASP runs used 150 steps per planning call. I filed the rule for the two budgets before I read any GRASP result. The table "Tasks solved (%) with each published remedy" (Table 2 of the submitted report) lists both budgets, and $\ddagger$ marks a cell of this table that relies on 150 steps.

## Skill-JEPA [coddou2026skilljepa]

Skill-JEPA trains the action encoder as a conditional VAE. For a segment with the pooled code $e$ of the action encoder and the start state $z_t$, the posterior is $q(u\mid e,z_t)=\mathcal{N}(\mu,\mathrm{diag}\,\sigma^2)$, the prior is $p(u)=\mathcal{N}(0,I)$, and a decoder reconstructs the segment from $(u,z_t)$. The loss is

$$
L=L_{\text{base}}+L_{\text{rec}}+\beta\,\mathrm{KL}\big(q\,\|\,p\big),\qquad \beta=0.01,
$$

where $L_{\text{base}}$ is the loss of plain. The predictor consumes a sample of $u$ in training and the mean $\mu$ in evaluation.
I train the model from scratch with the schedule of plain. At every planning call the planner starts from the prior, with one candidate at 0 and the others drawn from $\mathcal{N}(0,I)$, as in the paper.
My implementation differs from the paper as follows.

1. A skill of the paper encodes four raw actions of a single-level model, and its decoder returns the actions that the agent executes. Here a skill encodes one level-2 segment (two level-1 steps), the decoder serves the training loss only, and level 1 receives the imagined state as its subgoal.
2. The encoder and the decoder of the VAE are MLPs on the pooled code of the H-JEPA action encoder. The paper uses transformers.
3. The skill has 4 dimensions, which is the latent-action dimension of H-JEPA. The paper uses twice the dimension of the raw action.
4. The paper plans with CEM and sets no bound on the skills. I keep the gradient planner and its box, which I compute from the stored posterior means. As a check, I also evaluate with the box of the prior itself ($\pm 2.054$ per dimension) in four environments (the table "Tasks solved (%) with each published remedy", which is Table 2 of the submitted report).
5. The training keeps the schedule of plain (5 epochs at $10^{-5}$), whereas the paper trains for 10 epochs with a peak rate of $5\cdot 10^{-5}$.
