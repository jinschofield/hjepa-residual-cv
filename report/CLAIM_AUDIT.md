# Claim audit: report/main.tex (+ agent_log.tex, graveyard.tex, refs.bib)

Audit date: 2026-12-13. Report text and cited paths were not trusted. Each claim was checked against the primary file, code line or paper.
- Result trees: `/scratch/js16012/hjepa_home/results` (abbreviated `R/`).
- Diagnostics: `/scratch/js16012/tmp/bypass` (abbreviated `B/`).
- Planning logs: `/scratch/js16012/hjepa_talks/cv_thu/hijack` (abbreviated `H/`).

Recomputation:
- Means over seeds come from the `metrics.yaml` files (`success_rate`).
- Keep shares come from `B/collapse_dec10_table.py`, run unchanged.
- Real-pair shares come from `B/forward_share_truth_dec10_*.json`.
- Planning-log figures come from `H/pooled_table_full.md`, `H/paired_full.md` and `H/reach_q_full.json`.
- Compute comes from the planning_compute.json files, re-summed, plus `flops_pusht_resid.json`.
- Correlations and within-group Spearman come from `report/data/fws_corr_dec9.json` (scipy).
- References were checked by a separate pass that read each arXiv abs or html page.

Status: **V** = VERIFIED, **M** = MISMATCH, **U** = UNSUPPORTED (no primary source found on Torch), **A** = AMBIGUOUS (the number is right, but the wording overclaims or can mislead), **P** = PENDING.

## Table

| line | claim | source | recomputed | status | fix suggestion |
|---|---|---|---|---|---|
| 47 | Plain L2 keeps 11% of off-data change, L1 38% (AntMaze) | `B/collapse_dec10_ant_{l1,up}.json`, table script | L2 0.106/0.111/0.109 (median 0.11); L1 0.375 (one training seed) | V | — |
| 48 | On real data plain keeps differences at real rate | `B/forward_share_truth_dec10_*.json` | see 233-234 | V | — |
| 49 | One in four new plans reverses | `H/pooled_table_full.md` row 2 | 24% | V | — |
| 49 | Plans need moves agent cannot make | `H/reach_q_full.json`, pooled row 4/5 | 31% reached; 99% beyond p95 | V | — |
| 52 | Residual keeps 81%; reversed 24%→16% | collapse json; pooled row 2 | 0.8345/0.8364/0.7712, mean 0.814; 24%/16% | V | 81% is a mean over seeds, but the table uses medians (0.83). State which one. |
| 53 | Residual raises success "in all six visual control environments" | Scene: `R/scene_l2o_*_fd2/{scene_l2_seg,cpu,cpu_o80,scene_l2_seg_o80}/p4?/metrics.yaml`; Reacher: none on Torch | Scene at the default H-JEPA goal offset of 20 steps (config `scene_l2.yaml` default): plain 48/52/48 = **49.3**, residual 36/42/48 = **42.0** (GPU); CPU run 45.3 against 45.3. The reported "12 to 16" is the 80-step variant (`cpu_o80`): 12/12/12 against 12/12/24; the GPU 80-step run gives 11.3 against 15.3. | **M** | Say Scene at 80-step goals, one training seed. Report the 20-step result (residual is worse or equal). Drop "all six". |
| 54 | Residual's chosen latent actions are "as far from the data" | `H/paired_full.md` row 4 | 25.4x→33.9x, paired +8.45 [+5.62, +11.39], residual farther in 39/50 | A | They are *farther*, not "as far". |
| 56 | "Most of the gain with the gradient planner runs through the gradient route" | `report/data/causal.json` | share removed by block: FourRoom 76%, Push-T >100%, Cube 50%; planner seed 42 only | A | Say "50% to 100%, one planner seed". |
| 65-66, 186 | H-JEPA/HWM hierarchical, top-down receding horizon | arXiv 2610.06805, 2604.03208 | — | V | — |
| 76 | Schematic caption: plain and residual share network, loss, data | `h_jepa/models/jepa.py:281-300` | the residual arm also builds an unused `delta_net` (MLP), never used in `resid` mode | V | Optional footnote |
| 90-95 | Residual: ẑ' = z + P(z,u); same network/loss/data/planner | `jepa.py:297` `if mode == "resid": return state + eps`; `train_l3.py:507,593-596` | matches | V | — |
| 110 | Block removes 50–100% of gain; add-route recovers 90% FourRoom, none Push-T/Cube | `causal.json` (from `R/*_fd2/{wp,idcut,idadd,erase}/p42`) | 76%/>100%/50%; 29.3/32.7 = 89.8%; Push-T 39.3→39.3; Cube 38.7→37.3 | V | — |
| 123 | State-space MBRL predicts change by default (PILCO, MBMF, PETS) | papers | delta targets in all three | V | — |
| 124 | Lambert 2022: delta vs direct targets, mixed results | arXiv 2203.09637 | — | V | — |
| 125-126 | C-SWM additive updates; PLSM latent change | papers | — | V | — |
| 127-130 | CTWM: z' = z + T(z,a), latent geometry; Reacher/Cube/Two-Room/Push-T with CEM; SIGReg 83.3→81.8, 91.5→88.7, 64.8→78.0 | arXiv 2610.01373 Table 7 | numbers correct; Two-Room 88.8→90.3 left out | V | Optionally add Two-Room so the list is complete |
| 131 | CTWM extras "read from its released code"; "a predictor of width 64" | CTWM App. A Table 3, Sec 3.3 eq. 35 | β = 0.1 and the (1+β)T rollout are stated in the paper. 64 is the latent dimension D, and the predictor has "width D". The full method uses log-det at D = 64. | **M** | Cite the paper. Say "latent dimension 64". |
| 132-138 | Slow SVReg, ResWAM, ResWM, ResDreamer, RLA-WM descriptions | arXiv pages | all match | V | Bib: `wang2026reswam` has no author field and the key is wrong (first author Chongyu Fan); `xu2026resdreamer` has no author field |
| 141-143 | Agrawal et al. two failures (off-data states; flat regions/poor minima) | arXiv 2512.09929 | — | V | — |
| 144 | "They fix both by fine-tuning on planner-made trajectories" | same | The main method (AWM) fine-tunes on *adversarially perturbed expert* trajectories. OWM (planner-corrected trajectories, needs a simulator) barely changes the landscape. | **M** | "They fine-tune on planner-made (OWM) or adversarially perturbed expert trajectories (AWM)." |
| 146 | Terver: gradient planners fail on navigation and contact-rich tasks | arXiv 2512.24497 | — | V | — |
| 147, 653 | Terver "read the identity term of residual blocks as a source of error growth" | same, App. D Remark 2 | The remark is about the whole block Jacobian I+J (spectral norm > 1), offered with spectral normalisation as a fix. It is not about the identity term alone. | A | "argue in an appendix remark that residual blocks (Jacobian I+J) make rollout error expansive" |
| 148 | GRASP stops gradients through state inputs (brittle Jacobians) | arXiv 2602.00475 | — | V | — |
| 150 | ResNet, identity mappings, LSTM, shattered gradients | papers | — | V | — |
| 153 | Optimisers exploit model errors (Boney; COMs) | papers | COMs is offline design optimisation, not control | V | — |
| 154, 191 | HWM clips to 2nd–98th percentile; H-JEPA uses the same box | HWM App. B; H-JEPA App. E; `config/train/*_hjepa_l2.yaml` queue_size 4000 | HWM clips at each CEM iteration, H-JEPA after each optimiser step | V | Optionally cite H-JEPA at L191 as well |
| 155-157 | Skill-JEPA, ACID, ID-WM descriptions | arXiv pages | — | V | — |
| 178-180 | Frozen L1; only L2 trained, segments fixed length 2 | `config/train/*_hjepa_l2.yaml` (stride 2); arms `l2o_fixed2*` | — | V | — |
| 181 | `--factored_mode resid --factored_lambda 0`, `factored_combine` | `train_l3.py:507-508,593-596`; `jepa.py:293-300` | matches | V | — |
| 183 | MLP encoder "width 384 in AntMaze, 192 elsewhere" | `config/train/<env>_hjepa_l2.yaml` | encoder `hidden_dim` is **384 in every environment**; the *output* (`level2.wm.embed_dim`) is 384 in AntMaze and 192 elsewhere | A | "MLP encoder (hidden 384) to a 384-d (AntMaze) or 192-d state" |
| 183 | depth/heads per env; AdamW, lr 1e-5, batch 128, 5 × 71,875 steps "(train_l3.py defaults)" | `train_l3.py:457-458,538,603`; configs | depth/heads match (5/12, 4/8, 6/16). Batch 128, 5 epochs and 71,875 steps are defaults. The lr default is `None`, taken from config `level2.lr: 1.0e-05`. | V | Say lr comes from the config |
| 190 | Search starts from mean/spread of stored set plus noise | H-JEPA App. E; queue_size 4000 | — | V | — |
| 196 | Six environments, sources of data | configs; OGBench paper | — | V | — |
| 197-199 | 50 tasks; far goals 3 doors / 5 cells; standard tasks follow H-JEPA | eval_config `num_eval: 50`; `fourroom_tp35_cross3_goal115_n50_d1.pt`, `expert_grid_d5_n50.pt`; authors' `ant_l2.yaml`/`fourroom_l2.yaml` use d3 / cross2 | matches | V | — |
| 201 | 3 training × 3 planner seeds for AntMaze/FourRoom/Push-T/Cube | `R/fourroom_l2o_fact_fixed2_resid{,_ts43,_ts44}_fd2/fourroom_l2_seg/p4?` | **4 of 9 FourRoom residual runs are unfinished**: no metrics.yaml, 48/46/49/47 of 50 tasks done | A | State that 4 runs are partial, or finish them |
| 205 | "Two scripts ... read every number in the figures from the result files" | `report/scripts/make_figures.py` | Figure 3a numbers are **hard-coded** (`NEAR = {...}`, "Source: advisor deck slide") | **M** | Read them from `R/<arm>_fd2/<env>_l2_seg/p4?/metrics.yaml`, or change the sentence |
| 213-218 | Keep-share definition, push 0.1, validation data, nothing trained | `B/collapse_prediction_dec10.md` (B1); `collapse_dec10.py` | matches | V | — |
| 223 | AntMaze plain L1 38%, L2 11% (all three seeds) | collapse table | 0.38; 0.106/0.111/0.109 | V | — |
| 224 | plain L2 7–21%; plain L1 38–69% | collapse table | L2 0.21/0.11/0.20/0.07; L1 0.69/0.38/0.67/0.51 | V | Say that L1 is one training seed |
| 225 | Three-level plain: L3 < L2 in all four (AntMaze 7% vs 42%) | collapse table P4 | 0.10<0.39, 0.07<0.42, 0.14<0.33, 0.03<0.13 | V | — |
| 233 | AntMaze real 58%, plain 59% | forward_share_truth ant | mean over seeds of median: 0.580 / 0.587 | V | — |
| 234 | Pooled real share 0.40–0.80; both models within 0.03 except Cube plain s42 (0.04) | same, 4 envs | real 0.402–0.803; abs diff ≤ 0.030 except Cube plain s42 0.041 | V | — |
| 239 | Filed test: keep conditions held in all four; verdict FAIL; action-only condition failed at every level | `B/collapse_prediction_dec10.md`; table output | P1/P3 keep parts hold 4/4; the R² parts fail 4/4; P2 3/4; verdict FAIL | V | — |
| 243 | 50 tasks, 1,550 planning steps | pooled table | 50 / 1550 | V | — |
| 245 | Reversal = >90° (cos<0); 24% | pooled row 2 | 24% | V | — |
| 246 | Agent reaches 31% of subgoals | `B/hijack/reach_q.py`; reach_q_full.json | 0.305. "Reached" means the next real latent is within half the planned distance (squared-distance ratio < 0.25), judged at the next planning call. | A | Give the definition |
| 246 | 99% of chosen latent actions beyond p95 NN distance | pooled row 4 | 99% | V | — |
| 246 | 98%: chosen plan beats snapped plan and 64 real-latent plans | `hijack_analyze.py` (win = cost < min(snapped, 64 random)); pooled row 5 | 98%. The comparison uses the planner's *own imagined* cost. | V | Say "by the model's imagined cost" |
| 249, 262 | Task chosen by a fixed rule (plain fails, residual solves, max promised progress) | `scripts/demo_video/README.md`, `RULE_failure_task.md` | Task 30 meets the rule on the p42 runs (`R/l2o_fixed2_fd2/ant_l2_seg/p4{2,3,4}` all fail task 30). In RULE_failure_task.md (line 41), task 30 is *not* a candidate under the valid sweep, where plain succeeds. | A | The caption already says "Plain solved this task in a later run". Add that the later rule excludes it. |
| 252-254 | Median 9% promised per plan; gap shrinks 8% after 35 plans; residual reaches goal at step 284 | demo README (secondary); `R/l2o_fact_fixed2_resid_fd2/ant_l2_seg/p42/chunks/tasks_030-031.json` | the standard run gives `steps_to_success: 285` and the demo run 284. The 9% and 8% come from the README only. | V | Note that the demo is a re-run |
| 283 | Fig. properties caption (k=4 ratio; push 0.25 via diag_why) | `make_figures.py` Fig 2; `data/anchor_k_*.json`, `fws_corr_dec9.json` | matches | V | — |
| 290 | Residual 81% (83.5, 83.6, 77.1); plain 11% | collapse ant_up | 0.8345/0.8364/0.7712 | V | — |
| 291 | Residual 78–93%; plain 7–21% | collapse table medians | 0.89/0.83/0.93/0.78; 0.21/0.11/0.20/0.07 | V | — |
| 292 | Push 0.25: plain .23/.31/.28/.12/.65; residual .79/.87/.91/.75/.99 | `data/properties.json` (means) | 0.226/0.314/0.276/0.119/0.652; 0.786/0.869/0.913/0.752/0.989 | V | — |
| 294 | Residual on real pairs 60% vs real 60% | forward_share_truth ant resid | 0.596 / 0.596 | V | — |
| 296 | Cube residual 0.78 off data; real Cube 0.38 | collapse table; truth cube plain real median mean | 0.78; 0.379 (0.395 on the residual's pairs) | V | — |
| 306 | Extra move plain 1.56/1.44/1.53/1.38/2.59 | properties.json | 1.561/1.436/1.534/1.375/2.586 | V | — |
| 307 | Extra move residual 0.80/0.57/0.76/0.58/0.37 | properties.json | 0.805/0.575/0.757/0.580/0.372 | V | — |
| 311 | "For residual, a bigger latent action gives a smaller move" | properties.json per seed | FourRoom seed 44 **1.03** and Push-T seed 43 **1.04** are above 1 | A | "on average; not in every seed" |
| 316-318 | 24%/16%; paired −7 pts, CI −11 to −3; 35 of 50 | paired_full row 2 | −0.069 [−0.112, −0.025]; 35/15 | V | CI upper −2.5 can round to −2 or −3 |
| 319 | Plain solves 21, residual 25 in these runs | paired_full header | 21 / 25 | V/A | The GPU twins at training 42 / planner 42 (`R/{l2o_fixed2,l2o_fact_fixed2_resid}_fd2/ant_l2_seg/p42`) give plain **50**, residual **46**. Say that these CPU log runs differ from the GPU evaluation. |
| 331 | Subgoals 31%→24%; paired −7, CI −11 to −2; better 17, worse 28 | reach_q_full.json | −0.065 [−0.112, −0.019]; 17/28/5 | V | — |
| 332 | 99% / 100% beyond p95 | pooled row 4 | 99% / 100% | V | — |
| 333 | Median NN ratio 25x / 34x; uniform box 32x; Gaussian 13–14x | paired row 4; pooled ref row | 25.4/33.9 are *means over tasks of per-task medians* (pooled medians 24.5/31.6); 31.5/32.4; 12.9/14.2 | V | Say "mean over tasks of the per-task median" |
| 334 | Chosen plan beats every real plan in 98% (both) | pooled row 5 | 98% / 98% | V | — |
| 335 | Plan tracks reality "median 0.53 against 0.56"; path efficiency 0.22/0.24 | pooled row 1 / paired row 1 | pooled medians **0.53 / 0.54**; 0.56 is the paired mean over tasks (0.531/0.562); path efficiency 0.22/0.24 | M (minor) | Use 0.53 against 0.54 (pooled median), or label as task means |
| 336 | Plain snapped before execution 26/50 vs 21 (one run) | pooled table footnote | 26/50 against 21/50 | V | — |
| 354 | Fig. success caption: AntMaze–Cube 3×3×50 | metrics.yaml | FourRoom residual has 5 finished runs and 4 partial | A | As for L201 |
| 361 | AntMaze 35→49 | `R/l2o_{fixed2,fact_fixed2_resid}{,_ts43,_ts44}_fd2/ant_l2_seg/p4?` | 35.1 → 49.1 (9 runs each) | V | — |
| 362 | FourRoom 70→100 | `R/fourroom_*_fd2/fourroom_l2_seg` | plain 70.0. Residual 99.6 over the 5 finished runs; pooled over finished tasks 436/440 = **99.1**. The causal section uses 98.7 at p42. | A | Report 99, flag the partial runs, and make 100 / 99 / 98.7 consistent |
| 363 | Push-T 39→48 | same | 39.3 → 47.6 | V | — |
| 364 | Cube 43→56 | same | 43.1 → 56.0 | V | — |
| 365 | Scene 12→16 | see L53 | 80-step goals (cpu_o80) 12.0 → 16.0, where 16 rests on one planner seed at 24. At the default 20-step goals: 49.3 → 42.0 (GPU), 45.3 → 45.3 (CPU). | **M** | See L53 |
| 366 | Reacher 97→100 | no result file on Torch (`/scratch/js16012/burst_results` has no Reacher) | — | **U** | Copy the Bursting metrics to Torch and cite them |
| 372-376 | ID-WM 50% at d=75 (vision); up to 15 replans; 2,000 steps state-based; no vision step budget; DINO-WM metric | arXiv 2610.42146 Table 3, Sec 4.4, 4.6, Table 10, Sec 6.11.1 | all match | V | — |
| 373 vs 665 | "I did not run ID-WM" vs Table caption "ID-WM: my re-implementation ..., training seed 42" | main.tex | contradict each other | **M** (internal) | Keep one. The row is still `\tbd`. |
| 378 | 47.6% ± 2.4 SEM, 9 runs | Push-T residual metrics.yaml | mean 47.56; SD 7.13; SEM 2.38 | V | SEM treats the 9 runs as independent (3 models only) |
| 379 | 1.83e6 fwd-equiv; L1 33,876; L2 587,558; weights 2× and 3× | planning_compute.json × 9 (re-summed: horizon × samples × iters / 50); `flops_pusht_resid.json` | L1 33,876.3; L2 **587,557.3**; r1 = 2.000, r2 = 3.000; total 1,830,424 | V | 587,557, not 587,558 (rounding) |
| 380 | ID-WM 1.35e6 per plan; ×8–15 = 1.08e7–2.03e7 | `compute/src/plot_scatter.py` | 1,125,000 + 225,000 = 1.35e6; 1.08e7; 2.025e7 | V | — |
| 382 | "Similar success with 6 to 11 times fewer forward passes" | above | 5.9–11.1 | A | Forward passes of models of different size; ID-WM count derived; different task draws. Add "derived, not FLOP-matched". |
| 388-389 | Single-level residual = CTWM's SIGReg+residual ablation, not CTWM | CTWM Table 7 | — | V | — |
| 391 | Training seed 42, planner seeds 42/43/44 | `data/lower_level_dec9.json` | Push-T is stored as single means (37, 50) | V | — |
| 394 | FourRoom 15→65, Cube 21→50, Push-T 37→50, AntMaze 23→30, Scene 45→48 | lower_level_dec9.json; Push-T `R/pusht_lewm{,_resid}/cpu_flat/p4?` | 14.7→64.7, 21.3→50.0, 37.3→50.0, 22.7→30.0, 45.3→48.0. Only Push-T has a primary file on Torch; the rest are pasted Bursting log lines. The GPU Push-T ordinary run (`pusht_flat`) gives 40.7. | V (values) / U (primary for non-Push-T) | Copy the Bursting metrics.yaml to Torch |
| 396 | Reacher hard o25/o50/o100 values; residual does not help | lower_level_dec9.json (pasted logs) | match the JSON; means 46.7/72.7/86.0 against 36.7/70.7/87.3 | V (JSON) / U (primary) | As above |
| 397 | Gain holds without latent actions | L394 | Reacher no gain; Scene roughly a tie | A | "in four of six" |
| 406 | FourRoom 3 doors: 1.3 / 0.7 / 24 / 68 | `R/fourroom_*_fd2/cpu_c3/p4?`; data/far_goals.json | 1.33 / 0.67 / 24.0 / 68.0 | V | — |
| 407 | AntMaze 5 cells: 8.7 / 4.7 / 5.3 / 28.7 | `R/*_fd2/ant_l2_seg_d5/p4?` (GPU, 50 chunks) | 8.67 / 4.67 / 5.33 / 28.67 | V | — |
| 408 | Flat planner 0/50 at FourRoom 3 doors, all three planner seeds | `R/fourroom_hjepa_l2/cpu_flat_c3/p4?` | 0/0/0 | V | — |
| 410 | "In FourRoom it [residual] gives most of the effect alone" | far_goals.json | residual alone +22.7 of the combined +66.7 (34%) | **M** | "Residual alone gives a third of the combined gain; the two interact" |
| 414 | 6 cells plain 4.7, recipe 6.0; 9 cells 0 and 1.3 | `/scratch/js16012/burst_results/l2o_fixed2_fd2/ant_l2_seg_c{6,9}_burst` | plain 2/6/6 = 4.67 ✓, 0/0/0 ✓. Full-recipe runs are not on Torch (only pasted log names). | V (plain) / U (recipe) | Copy the recipe metrics |
| 429-430 | LeWM+CEM 5.3 / 7.3; LeWAM off 6.0, on 70.7 | `R/pusht_lewm{,_resid}/pusht_flat_lewmcem`, `R/lewam_pusht/{pusht_flat_gaussprop,pusht_flat}` | 6/6/4, 2/12/8, 10/6/2, 70/70/72 | V | — |
| 432, 694 | H-JEPA planners solve most among world-model-only methods | table | 39/48 against ≤12 | V | — |
| 449 | "Across 321 trained top levels ... |ρ| ≤ 0.50" | fws_corr_dec9.json | 321 = 317 in the four correlated envs + 4 Scene points; max |ρ| 0.500 | A | Say 317 models in four environments |
| 449, 636 | Relation "not within either group"; "Inside either group, neither property predicts success" | fws_corr_dec9.json, within-group Spearman | Within-group correlations exist: Push-T no-copy fwd ρ = **−0.43** (n = 90, p < 0.001); AntMaze no-copy fwd **+0.28** (p = 0.015); Cube copy fwd **−0.72** (p < 0.001); Cube no-copy extra +0.32 (p = 0.018) | **M** | "Within groups the sign is inconsistent and sometimes reversed" |
| 458 | Caption: FourRoom residual 98/98/100, last on 49 of 50; Push-T pool 594 | `R/fourroom_l2o_fact_fixed2_resid_ts44_fd2/fourroom_l2_seg/p42` (49 chunks, all solved); causal1_notes | matches | V | — |
| 465 | `ZSNAP_MODE` in jepa.py; block = sg(z)+P; add = P+(z−sg z); erase = nearest real state, straight-through | `jepa.py:660-685` | matches | V | — |
| 469 | Block: FourRoom 99→74, Push-T 47→23, Cube 59→49; 76% / all / 50% | causal.json | 98.7→74.0 (75.5%); 47.3→23.3 (300%); 58.7→48.7 (50%) | V | — |
| 470 | Add: FourRoom 66→95 (90%); Push-T 39; Cube 37–39; **Scene 11 to 12** | causal.json; `R/scene_l2o_fixed2_fd2/{wp80,idadd}/p42` | 66→95.3 ✓; Scene plain p42 = 12, idadd = 12 → **12 to 12** (80-step goals, one seed; the deck notes say "Scene 12 to 12") | M (minor) | "Scene (80-step goals, one seed): 12 to 12" |
| 471 | Erase: FourRoom 99→85 (41%), Cube 59→41 (90%); plain+erase 66→75 | causal.json; `R/fourroom_l2o_fixed2*_fd2/erase/p42` | 85.3 (40.8%); 40.7 (90%); 76/72/76 = 74.7 | V | — |
| 482 | Bound on plain's latent actions: Push-T +10 vs +8; Cube 2 of 13; AntMaze −3; FourRoom −5 | only `hjepa_talks/deck_advisor/m1fix/causal1_notes.txt` (deck notes) | no result dir identified. AntMaze CPU `snap`/`q2` dirs are invalid (OSMesa bug); confirm this AntMaze number is not from one. | **U** | Cite the result dirs and check the device and chunking |
| 483 | Carry: FourRoom 66→25 (34/26/14) | `R/fourroom_l2o_fixed2*_fd2/carry/p42` | 34/26/14 = 24.7 | V | — |
| 492-494 | Filed CEM prediction and rule | `B/cem_resid_prediction_dec8.md` | matches | V | — |
| 498-500 | FourRoom CEM plain 22, residual 72; gain +50 vs +33; r = 1.53 | `R/fourroom_*_fd2/cem2/p42` | 22/72 at seed 42; 50/32.67 = 1.53. This mixes a seed-42 CEM gain with a 3-seed GD gain; the seed-matched figure is 50/32 = 1.56. **Newer data exist**: seed 43 CEM 22 against 78; seed 44 plain 38, residual 10/50 tasks done. | V (stale) | Update with seed 43 (2-seed gain 53, r ≈ 1.6) |
| 505 | CTWM saw "small and mixed residual gains under CEM" | CTWM Table 7 | true only under SIGReg; under log-det (the full method) residual wins all four (mean 86.4→91.6) | **M** | "small and mixed under SIGReg; consistent under its log-det regulariser" |
| 513-514, 575-584 | Transplant: inconclusive by rule; D < 0.5 everywhere; diffs 0.002–0.015; FourRoom 98%, cos 0.77/0.81; R² ≤ 0.09 | `B/transplant_table_dec9_out.txt`; `transplant_prediction_dec9.md` l.33-34 | matches (max R² 0.09, Scene) | V | — |
| 517, 646-655 | Six-step error: AntMaze 0.48/0.48/0.38 vs 0.48/0.48/0.39; Scene 0.157; FourRoom 0.018/0.015; Push-T 0.65/0.57; Cube 0.075/0.069; growth Push-T 2.3–3.0 vs 3.4–3.7, overlap elsewhere | `data/compose2.json` | all match (FourRoom 0.0183/0.0154; Cube 0.0747/0.0688) | V | — |
| 609-617 | Transplant table values | transplant_table_dec9_out.txt | match | V | — |
| 628-632 | Filed ρ ≥ 0.3 in 3 of 4; fwd .38/.50/−.20/.23 (n 89/44/110/74); extra −.27/−.41/−.06/−.33 | fws_corr_dec9.json | match | V | — |
| 635 | 66 with copy, 255 without | fws_corr_dec9.json | 66 / 255 (sum includes 4 Scene points) | V | — |
| 637 | Cube copy group: largest forward share solves fewest | within-group ρ | −0.72 | V | — |
| 672-673 | H-JEPA Push-T 39 / 48 | metrics.yaml | 39.3 / 47.6 | V | — |
| 674-677, 681 | LeWM+CEM, LeWAM rows | as L429 | match | V | — |
| 676, 690 | LeWM+CEM horizon 15: 12 (seed 42) | no file (report says so) | — | U | Find the file or drop the row |
| 678 | ID-WM row | — | `\tbd` | P | — |
| 688 | "0 of the 50 task episodes appear in the training file" | no script or output cited | — | U | Cite the check script/output |
| 689 | LeWAM paper reports LeWM+CEM 3.3% at d=75 | LeWAM (arXiv 2610.12818) Table 5 | 3.3 ± 2.3 | V | Add `\cite{fu2026lewam}` (already in the bib) |
| 691 | LeWAM policy-off: 32 Gaussian proposals, horizon 15, 5 refinement steps, trust region 0.01 | `baselines/lewam/lewam/eval/planners.py` (default `num_proposals=32`); eval_config horizon 15 | the refinement steps and the trust region are not recorded in `R/lewam_pusht/pusht_flat_gaussprop/p42/eval_config.yaml` | A/U | Log the adapter settings with the run |
| 702-714 | Single-level table values | lower_level_dec9.json | match (Reacher residual 98) | V | — |
| 722-733 | CEM table: GD 66.0/98.7, 39.3/47.3, 38.7/58.7; CEM 22/72 | causal.json; cem2 | match | V | — |
| 745-747 | Lower-level table rows | metrics.yaml | match (FourRoom 100 caveat as L362) | V/A | — |
| 761 | Corr figure caption, Spearman + 95% bootstrap | fws_corr_dec9.json `ci` | present (percentile bootstrap) | V | — |
| 768 | Single-level recipe "4 epochs, batch 64; AntMaze 1 epoch" | only the note in lower_level_dec9.json | no training log on Torch | U | Cite the train configs/logs |
| 775, 782 | Overshoot and error-growth captions (sources, 125 vs 2,800–4,000 windows) | make_figures_extra.py; compose2.json `n` | 125; 2,800–4,000 | V | — |
| AL 22 | Erase failed its own prediction "below 85 in every seed": 84/88/84 | `B/zsnap_prediction_dec6.md` l.12; erase p42 metrics | matches | V | — |
| AL 35 | OSMesa bug: later chunks 1/45 against 23/45; "No number in this report comes from an affected run" | memory `osmesa-multichunk-eval-bug.md` | the AntMaze figures checked are GPU (d5, ant_l2_seg) or one process per task (hijack). The AntMaze bound result (L482) is unchecked. | A | Confirm L482 |
| AL 49 | Prediction files: "Two failed and are reported as failed" | cem_resid_prediction_dec8.md; collapse_prediction_dec10.md; zsnap file pred 3 | The CEM rule also failed (main.tex L500), as did the collapse verdict (L239). The zsnap carry prediction (plain + carry +10) failed too. | **M** | Count all failed filed predictions |
| AL 54 | "Every figure is drawn by one script from the result files" | make_figures.py | Fig 3a hard-coded (see L205) | **M** | As L205 |
| GY 77 | Six-step AntMaze 0.448 vs 0.449; Push-T 0.65 vs 0.57 | compose2.json | 0.448 / 0.449 | V | The test covers 5 envs, but Scene has 1 seed, not 3 |
| GY 87-91 | Erase 84/88/84; carry 34/26/14; idadd 66/72/60→96/90/100, Push-T 40/36/42, Cube 42/36/34; CEM 22/72, gain 32.7, r 1.53; transplant D; ρ values | result files above | match | V | — |
| GY other rows | Numbers cited to memory notes (`hjepa-*.md`, `hier-jepa-project.md`, etc.) | memory notes, not result files | not traced to primary files in this audit | U (not checked) | Trace each to its result file, or label them "from the project notes" |

### PENDING (red placeholders)
- L37 authors/team/NetIDs; L38 date; L399 single-level extra move and keep share; L421 lower-level table; L507 final CEM numbers; L543 individual contributions; L546 grader access.
- L678 ID-WM row; L702/709-714 three-training-seed single-level columns and Reacher ordinary; L722/730-731 CEM Push-T and Cube; L739/746-753 lower-level rows.
- agent_log.tex L7, L14 team items.

## Ranked problems (MISMATCH / UNSUPPORTED / AMBIGUOUS)

1. **L53, L365 (and L109, L359, L537): Scene "12 to 16" is the 80-step goal variant.** At H-JEPA's default 20-step Scene goals, the residual is worse or equal: 49.3 against 42.0 on GPU, 45.3 against 45.3 on CPU. The 80-step gain rests on one planner seed (24 against 12). "Raises success in all six environments" is not supported. Reacher (97 to 100) has no result file on Torch.
2. **L205, agent_log L54: Figure 3a is hard-coded** in `make_figures.py` (`NEAR`, "advisor deck"). It is not read from result files, which contradicts the reproducibility claim. Most values agree with metrics.yaml. FourRoom residual and Scene do not.
3. **L449, L636: "neither property predicts success inside either group" is false.** There are significant within-group correlations, several with the opposite sign: Push-T no-copy −0.43, Cube copy −0.72, AntMaze no-copy +0.28.
4. **L144: Agrawal et al. is mis-described.** Their main fix (AWM) uses adversarially perturbed expert trajectories, not planner-made ones.
5. **L505: CTWM under CEM is "small and mixed" only under SIGReg.** Its full method (log-det) shows consistent residual gains, so the stated disagreement is overstated.
6. **L373 against L665: the ID-WM statements contradict each other** ("did not run" against "my re-implementation").
7. **L410: "in FourRoom it gives most of the effect alone" is wrong.** The residual alone gives 22.7 of the combined 66.7 points.
8. **L201, L354, L362: FourRoom residual "3×3" has 4 partial runs** (46–49 of 50 tasks). "100" should be about 99. The value is inconsistent with 98.7 in the causal section.
9. **L131: CTWM details are wrongly attributed to code.** The paper states them, and 64 is the latent dimension, not the predictor width.
10. **agent_log L49: "Two [filed predictions] failed".** At least three more failed: the CEM rule, the collapse verdict and the zsnap carry prediction.
11. **L482: bound-test numbers trace only to deck notes.** The AntMaze value must be checked against the CPU OSMesa-invalid `snap`/`q2` dirs (agent_log L35 claims none are used).
12. **L319: the planning-log runs (21 against 25) differ from the GPU twins at the same seeds** (50 against 46). The text should say these are separate CPU runs.
13. **L54: "as far from the data".** The residual's latent actions are significantly *farther* (25x to 34x, CI excludes 0).
14. **L183: "encoder width 384/192" confuses hidden and output width.** The hidden width is 384 everywhere. The lr comes from the config, not from the train_l3 default.
15. **L311: "bigger latent action gives a smaller move" fails in two residual seeds** (1.03 and 1.04).
16. **L246: "reaches 31% of subgoals" needs its threshold stated.** The threshold is a squared-distance ratio < 0.25, which means within half the planned distance.
17. **L147/L653: Terver is described as blaming the identity term.** Their remark is about the full I+J block Jacobian.
18. **L335: "median 0.53 against 0.56" mixes conventions.** Pooled medians are 0.53 against 0.54. **L470:** Scene add-route is 12 to 12, not 11 to 12.
19. **L382: "6 to 11 times fewer forward passes"** compares forward passes of different models, counted from derived settings on different task draws. Say "derived, not FLOP-matched".
20. **Unsupported on Torch:** Reacher (L366, L396), the single-level non-Push-T results (L394; only pasted Bursting log lines in `data/lower_level_dec9.json`), the AntMaze 6/9-cell full recipe (L414), LeWM+CEM horizon 15 (L676), the data-split check (L688), the LeWAM adapter refinement and trust-region settings (L691), the single-level training recipe (L768), and most graveyard rows (memory notes only).
21. **Bib:** `wang2026reswam` has no authors and the key is wrong (Chongyu Fan et al.). `xu2026resdreamer` has no authors. L689 has no citation (`fu2026lewam`). Minor: `nagabandi2018mbmf` year 2017, `he2016resnet` year 2015 (arXiv versions). All 28 cited references are real papers, and no reference is invented.
22. **Stale:** L498-500 and the CEM table. FourRoom CEM seed 43 is finished (22 against 78). Seed 44 is partly done.

## Addendum, 2026-12-18: style rewrite, closed TODO items, moves and cuts

This addendum covers the rewrite of 18 Dec (style contract of 18 Dec, `\todo` items, page limit). Line numbers in the table above refer to the text of 13 Dec, not to the present text. The audit rows were not re-run. Abbreviations as above, plus `BR/` = `/scratch/js16012/burst_results` (result files copied from Cloud Bursting) and `BM/` = `/scratch/js16012/tmp/bypass/bm16`.

Check that nothing was dropped: `report/scripts/style_diff_check.py` compares every numeric token, citation key, label and provenance comment of the text before the rewrite with the present text. Output: `report/style_diff_check.txt`. Two tokens occur one time fewer (6.0 and 7.3); both are the Section 6.5 duplicate listed under "Cuts".

### New or changed statements and their sources

| where (present text) | statement | source | status |
|---|---|---|---|
| Abstract | Blocking the gradient route removes 50% to 100% of the gain (one planner seed) | row "56" above (`report/data/causal.json`: FourRoom 76%, Push-T over 100%, Cube 50%) | V; replaces "most of the gain" as that row suggested |
| Abstract, Sec. 6.2, Conclusion | The single-level model gains in four of the six environments | Table "Single-Level Models": FourRoom, Cube, Push-T, AntMaze gain; Scene about the same (45 to 48); Reacher 97.3 to 98.0 | V for the table values; "four of six" is my count of clear gains |
| Sec. 6.2, Limitations | The extra move and the keep share are not measured for the single-level models | no diagnostic output for the `*_lewm*` models was located in `B/` or `report/data` | closes `\todo{extra move and keep share for the single-level models ...}` as "not run" |
| Sec. 7.2, App. I, Table "Gradient Descent (GD) Against CEM" | FourRoom CEM: seed 42 22/72, seed 43 22/78, seed 44 38 and a residual run stopped after 10 of 50 tasks (7 solved); three-seed gain +46.0 (CEM) against +32.7 (GD), r = 1.41; Push-T and Cube not run under CEM | `B/cem2_table.py`, output saved as `report/data/cem2_table_dec18.txt`; filed rule in `B/cem_resid_prediction_dec8.md` | V; closes `\todo{final CEM numbers ...}` and the `\todo` in the table caption |
| Sec. 7.2, Table caption | Seed-43 ratio 2.5 uses the standard GD run of plain (76); with the filed reference run (72) the GD gain is +26 and the ratio 2.15 | `report/data/cem2_table_dec18.txt` | A; both conventions are now stated in the caption |
| Sec. 7 | "Note that this account was formed after the CEM results of Section 7.2 were observed." | the CEM rule was filed on 8 Dec (`B/cem_resid_prediction_dec8.md`); the partial CEM result enters the report in commit `143f007` (9 Dec, 16:48), which has no three-part account; the account first appears in commit `79afb26` (9 Dec, 17:56) | V from the commit history; the sentence is new in this pass, and the team should confirm it |
| Sec. 5.1 | GPU evaluations of the same models and seeds give 50% and 46% | row for L319 above (ranked problem 12) | V; units added |
| Sec. 8, App. H.2, Table "QRL Heads Trained on Reduced Data" | residual + QRL at 10% of episodes: 76.7 (78/68/84) standard, 54.7 (46/58/60) five cells; difference to plain + QRL −6.0 [−14.7, +2.7] and −10.0 [−22.7, +2.7]; at 25%, five cells: 65.3 against 65.3, 0.0 [−10.0, +10.0]; 100% cells pending; 25% standard goals not run | `R/l2o_{fixed2,fact_fixed2_resid}_fd2/ant_l2_seg{,_d5}_dc_qrl_f{10,25}` chunk files; `report/scripts/coverage_cells.py` (paired task bootstrap, 10,000 resamples, seed 0, same method as `BM/paired.py`); output `report/data/coverage_cells.txt`; filed contrast in `B/t2g_both_prediction_dec13.md` (P3) | V; closes `\todo{residual-only + QRL cells}` in part (the 100% cells are pending) |
| Sec. 8, App. H.2 | residual + length loss + QRL against plain + QRL at 10%: −13.3 [−21.3, −4.7] | unchanged from the text of 13 Dec | A; my re-computation with `coverage_cells.py` gives −13.3 [−21.3, −5.3]. The number in the report was not changed. The earlier interval may come from another resampling seed. |
| Sec. 8, App. H.3, Tables "Learned Distances by Top Level" and "Filed Predictions for the Pending Cells" | residual + QRL and residual + T2G: 12 cells pending (heads trained, none of the 36 evaluation runs started); existing cells for no head, plain + head and both + head | `BM/resid_heads.md` (18 Dec, 04:34), `BM/rh_units.txt`, `B/resid_heads_prediction_dec17.md` | P |
| Sec. 8, App. H | T2G reference (Yu and Ye, arXiv 2611.05847); CRL and HILP expanded and cited | `refs.bib` (`yu2026t2g` added on 18 Dec from its arXiv abs page; `eysenbach2022crl`, `park2024hilp` and `zhou2024dinowm` were in `refs.bib` already) | V for `yu2026t2g`; the other three entries were not re-read in this pass |
| App. I, "Reacher at the Hard Tolerance" | o25 / o50 / o100 = goals 25 / 50 / 100 steps away; values per planner seed | `jobs/06_results/bursting/reacher/b_eval.sbatch`; `BR/reacher_lewm{,_resid}/reacher_flat_hard_o{25,50,100}/p4{2,3,4}/metrics.yaml` | V |
| Sec. 6.1 | Reacher rises from 97 to 100 | `BR/reacher_l2o_fixed2_fd2/reacher_l2_seg_o100/p4{2,3,4}` (96/100/96) and `BR/reacher_l2o_fact_fixed2_resid_fd2/reacher_l2_seg_o100/p4{2,3,4}` (100/100/100) | V; ranked problem 20 listed Reacher as unsupported on Torch, and the files are now copied to `BR/` |
| Figure "Single-Level Visual World Models", Table "Single-Level Models" | Reacher ordinary 97.3 (100/96/96), residual 98.0 | `BR/reacher_lewm/reacher_flat_o100/p4{2,3,4}/metrics.yaml`; added to `report/data/lower_level_dec9.json` (`note_ordinary`); figure redrawn with `report/scripts/make_figure_single_level.py` | V; the bar was drawn as "pending" before |

### Moves from the main text to an appendix (for the 9-page limit; each has a pointer in the main text)

1. Level-2 encoder, predictor and training settings; the code flag of the residual predictor; the compute; the figure scripts: Section 3 to Appendix "Experimental Set-up Details".
2. The three methods with a similar name (ResWM, ResDreamer, RLA-WM): Section 2 to Appendix "Experimental Set-up Details".
3. ID-WM protocol, settings and derivation of the forward-pass counts: Section 6.1 to Appendix "Baselines", subsection "Compute Comparison with ID-WM on Push-T".
4. Reacher at the hard tolerance (per planner seed, o25/o50/o100): Section 6.2 to Appendix "Additional Results, Tables and Figures".
5. Three planning-log measures (98% of planning steps; 0.53 against 0.54; path efficiency 0.22 against 0.24; 26 of 50 against 21 with snapped states): Section 5.2 to the same appendix.
6. AntMaze at six and nine cells (4.7 and 6.0; 0 and 1.3): Section 6.3 to the same appendix.
7. The values of the residual lower level (69.8 and 64.0; 100 and 99.8; 37.3 to 44.7; 44.7 to 49.3; 43.3 to 32.7; 64.0 to 54.0): Section 6.4 to the same appendix.
8. CEM at training seeds 43 and 44 (22 against 78, +56 against +22, ratio 2.5; 38, and 10 of 50 tasks with 7 solved): Section 7.2 to the same appendix and its CEM table.
9. Exploitation gap (1.28 [0.86, 1.79]; 0.32 [0.30, 0.34]; +0.86 / +0.34 against +0.28 / +0.13; 0.17 against 0.36; 76 / 80 / 100 / 100) and the coverage intervals (−13.3, −6.0, −10.0) and the reference sentence (82.7%, 68.7%, 42.0%, 8.7%): Section 8 to Appendix "Learned Distances".
10. The paragraph "Pending Experiments" (was "Things I am waiting on"): end of the main text to Appendix "Additional Results, Tables and Figures".

### Cuts (sentence removed, with the reason)

1. "I filed the prediction and the rule before any number was computed (\texttt{transplant\_prediction\_dec9.md})." in the transplant appendix, subsection on definitions. Reason: the same sentence stands in the summary subsection of the same appendix and in Section 7.
2. "LeWM with CEM at LeWM's published settings solves 5.3 (ordinary) and 7.3 (residual). LeWAM with its policy switched off solves 6.0." in Section 6.5. Reason: page limit; the same two sentences stand in Appendix "Baselines".
3. "Planning-time interventions show that most of the gain with the gradient planner runs through the gradient route of the copied state." in the abstract. Reason: the audit marked it A; replaced by the 50% to 100% sentence above.
4. "``pending'': not yet evaluated." in the caption of the single-level figure. Reason: no bar is pending after the Reacher values were added.
5. The fallback `\IfFileExists{graveyard.tex}{...}{... \todo{graveyard table}}`. Reason: dead code, as `graveyard.tex` exists; the file is now included directly.
6. `\date{\todo{submission date}}` is now `\date{December 2026}`.

No other sentence was cut. Wording changed throughout (headings as Title Case noun phrases, present tense, American spelling, caveats as "Note that ..." and "(aside from ...)").

### TODO marks that remain (they need the team)

- `main.tex`: authors, team name and NetIDs; each member's contributions; grader access to the repository.
- `agent_log.tex`: the team reviews every item; code or analysis that the team wrote or checked by hand.

### Sources of the items added to the Agent Log on 18 Dec

| item | source |
|---|---|
| Three rules set by the team (like-for-like baselines; causal test stays; order of the talk) | project notes `cv-course-project-rules.md`, `feedback-keep-causal-verification.md` |
| "Plans do not stop short" (5 Dec; 0.83 AntMaze, 0.77 FourRoom) | project note `plan-stops-short-source.md`; `R/diag/ambition_l2` |
| False statements in the draft (ten items) | ranked problems 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 17 and 21 above; fixed in commit `86aeeb9` |
| Talk script 84% and 8 points against 81% and −7 | project note `cv-course-project-rules.md`; rows for the keep share and the paired difference above |
| Missing OSMesa exports in `cpu_eval_cem.sbatch` (added 9 Dec) | project note `osmesa-multichunk-eval-bug.md` |
| Write race on `anchor.json` | project note `gpu-efficiency-packed-jobs.md` |
| ID-WM re-implementation 10 / 10 / 0% against 90 / 60 / 50% | `BR/idwm`; Appendix "Baselines" |
| Confounded penalty test (plain 66 to about 35) | `graveyard.tex` row, which cites `gradflow_prediction_dec6.md`; the result directory was not checked in this pass |
| CEM test unfinished | `report/data/cem2_table_dec18.txt` |
| LeWM + CEM horizon 15 and the data-split check have no located file | ranked problem 20 above (U) |
| Rewrite of 2 Nov dropped facts | project note `feedback-rewrite-keep-every-detail.md` |
| Idle GPU allocations (25 Nov, 41%) | project note `gpu-efficiency-packed-jobs.md` |
| Heavy work on the login node (26 Nov) | project note `no-heavy-work-on-login-node.md` |
| First weekly write-up rejected (10 Oct) | project note `writeup-style-ste.md` |

The project notes are the agent's dated memory files, not result files. Items that rest only on a note carry no number that enters a result of the report (aside from 0.83 / 0.77 and 41%, which appear only in the Agent Log).

### Still unsupported by a file on Torch (unchanged from the audit, for the team)

- LeWM + CEM at horizon 15 (12, seed 42): result file not located.
- The data-split check ("0 of the 50 task episodes appear in the training file"): no script cited.
- LeWAM adapter: refinement steps and trust region are not logged.
- The single-level training recipe (4 epochs, batch 64; AntMaze 1 epoch): stated only in a note inside `report/data/lower_level_dec9.json`.
- The bound-test numbers (Agent Log, graveyard): trace only to deck notes (`causal1_notes.txt`).
- The penalty test (plain 66 to about 35): cited to `gradflow_prediction_dec6.md` in the graveyard; the result directory was not checked.
- Most graveyard rows cite project notes rather than result files.
- The demo-strip numbers (9% and 8%) come from `scripts/demo_video/README.md` only.
- Single-level results outside Push-T and Reacher: `report/data/lower_level_dec9.json` holds pasted log lines; `BR/` now holds `*_lewm*` directories, which this pass did not re-read (aside from Reacher).

## Addendum, 18 Dec 2026 (06:20): Figure 4a aligned with Section 6.1
The repository sync found that `report/scripts/make_figures.py` drew Figure 4a from constants that disagreed with the text.
- FourRoom residual: 100 -> 99 (files: seven complete runs 100 / 98 / 98 / 98 / 100 / 100 / 100 and two partial runs), as in Section 6.1.
- Scene: the figure showed the 80-step goals (12 -> 16) under the title "Standard goals". It now shows the default 20-step goals (49 -> 42), which is the comparison the text and the abstract name; the 80-step values stay in the text. The caption says "Scene (default 20-step goals)".
- The far-goal pattern `ant_l2_seg_d5*` had started to match the learned-distance runs added after 13 Dec; it is now the exact directory. `data/far_goals.json` and panel (b) are unchanged.

## Addendum, 18 Dec 2026 (11:40): first residual-only cells with a learned distance
Source: `jobs/08_learned_distance/bm16/resid_heads.md` (copy of `/scratch/js16012/tmp/bypass/bm16/resid_heads.md`, refreshed 18 Dec 11:25), result directories `results/cube_l2o_fact_fixed2_resid_fd2/cube_l2_seg_dc_{qrl,t2g}` and `results/pusht_l2o_fact_fixed2_resid_fd2/pusht_l2_seg_dc_qrl` (training seed 42, planner seeds 42/43/44, 50 tasks each).
- Cube: residual + QRL 52.0 (56/48/52), residual + T2G 52.0 (50/48/58). E1 = +4.0 [-6.7, +14.7] and +7.3 [-4.0, +18.7]; E2 = -1.3 [-13.3, +10.0] and -1.3 [-12.0, +9.3].
- Push-T: residual + QRL 41.3 (36/44/44). E1 = -6.7 [-16.0, +2.7]; E2 = -4.0 [-13.3, +6.0]. Residual + T2G: third planner seed not complete.
- Filed rule (`resid_heads_prediction_dec17.md`): it requires E1 "above" in Cube for at least one head. Neither Cube interval excludes 0, so the rule fails whatever the remaining 27 runs show. Stated in Section 8 and Appendix H.3.
- Pending: FourRoom far, AntMaze standard, AntMaze five cells, FourRoom standard (both heads) and Push-T with T2G.

## Addendum, 19 Dec 2026: residual-only cells complete (34 of 36 runs), and a refinement pass

### Residual-only model with a learned distance
Source: `jobs/08_learned_distance/bm16/resid_heads.md` (copy of `/scratch/js16012/tmp/bypass/bm16/resid_heads.md` of 19 Dec 11:18). I re-read `success_rate` in the `p42`, `p43` and `p44` directories of each new cell under `/scratch/js16012/hjepa_home/results`; every value agrees with the file. Rule and definitions: `jobs/08_learned_distance/resid_heads_prediction_dec17.md` ("above" = at least +5 points with an interval that excludes 0; "below" = at most -5 with an interval that excludes 0).

| cell | residual + head (planner 42/43/44) | E1 | E1 verdict | filed E1 | E2 | directory |
|---|---|---|---|---|---|---|
| FourRoom far, QRL | 18.0 (16/16/22) | -27.3 [-41.3, -12.7] | below | above, about +10; 50 to 70 solved: wrong | -6.0 [-20.0, +7.3] (filed above: wrong) | `fourroom_l2o_fact_fixed2_resid_fd2/far_c3_dc_qrl` |
| FourRoom far, T2G | 93.3 (94/98/88) | +54.0 [+39.3, +68.0] | above | above, +20 or more; 60 to 95: correct | +69.3 [+58.7, +79.3] (correct) | `.../far_c3_dc_t2g` |
| AntMaze standard, QRL | 83.3 (86/80/84) | +0.7 [-6.7, +8.7] | no difference shown | correct | +32.0 [+21.3, +43.3] (correct) | `l2o_fact_fixed2_resid_fd2/ant_l2_seg_dc_qrl_f100` |
| AntMaze standard, T2G | 79.3 (76/86/76) | +1.3 [-7.3, +10.0] | no difference shown | correct | +28.0 [+15.3, +40.7] (correct) | `.../ant_l2_seg_dc_t2g` |
| AntMaze five cells, QRL | 64.0 (54/64/74) | -4.7 [-15.3, +6.7] | no difference shown | correct | +58.7 [+50.7, +66.7] (correct) | `.../ant_l2_seg_d5_dc_qrl_f100` |
| AntMaze five cells, T2G | 65.3 (72/64/60) | -3.3 [-16.0, +9.3] | no difference shown | correct | +60.0 [+52.0, +68.0] (correct) | `.../ant_l2_seg_d5_dc_t2g` |
| Push-T, T2G | 45.3 (40/42/54) | -3.3 [-14.7, +7.3] | no difference shown | correct | 0.0 [-8.7, +8.7] (correct) | `pusht_l2o_fact_fixed2_resid_fd2/pusht_l2_seg_dc_t2g` |
| FourRoom standard, QRL | 100.0 (100/100/100) | 0.0 [0.0, 0.0] | no difference shown | correct | +1.3 [0.0, +4.0] (correct) | `fourroom_l2o_fact_fixed2_resid_fd2/fourroom_l2_seg_dc_qrl` |
| FourRoom standard, T2G | pending | pending | - | - | pending | `.../fourroom_l2_seg_dc_t2g`: `p42` complete (100), `p43` has 19 chunk files and no metrics, `p44` is empty (checked 19 Dec) |

- Filed rule: fails. E1 is "above" in FourRoom far with T2G, and "below" in none of the other four settings, but it is not "above" in Cube for either head (addendum of 18 Dec, 11:40). The pending cell cannot change this.
- Run count: the report says 34 of 36 runs are complete. This counts `metrics.yaml` files; the brief I received said 35.
- Mode difference: QRL is added to the model cost and T2G replaces it (header of `resid_heads.md`). The report states that the FourRoom far contrast does not separate the kind of head from the mode. No mechanism is claimed.
- Coverage table: its two "100%" residual + QRL cells are the AntMaze QRL cells above (directories end in `_f100`), and they are now filled. The sentence on the fall from 100% to 10% (83.3 to 76.7; 64.0 to 54.7; plain 82.7 to 82.7 and 68.7 to 64.7) is a subtraction of table values, with no interval.
- The numbers of Cube E2 and Push-T + QRL moved from the text of Appendix H.3 to the new table of E1 and E2.
- New in the conclusion and the limitations: one takeaway on the learned-distance result, and "The learned-distance tests use one training seed."

### Refinement pass: cuts (each sentence repeated another one that stays)
1. "In Cube, the kept imagined values also matter on their own." (Section 7.1). The sentence before it now reads "both the route and the kept imagined values matter".
2. "Its results fail my filed prediction and show that the copy also helps a planner with no gradient. The causal tests hold for the gradient planner only." (Limitations, CEM item). Both statements stand in Section 7.2.
3. "Thus the residual predictor does not make the plans more reachable." (end of Section 5.2). The same statement opens the subsection.
4. "Note that the extra move and the keep share are not measured for the single-level models, meaning I have not checked that the two properties also appear there." (Section 6.2). Merged into the Limitations item on the same fact.
5. "The ID-WM comparison uses its paper number, a derived compute count and other task draws." (Limitations, seeds item). The Note of Section 6.1 says the same.
6. Section 8, third item: the two Cube intervals now stand only in Appendix H.3 and its table.

### Refinement pass: wording changed for accuracy or clarity
- Conclusion: "Most of its gradient-planner gain runs through the gradient route of the copy" is now "Blocking the gradient route of the copy removes 50% to 100% of its gain with the gradient planner (one planner seed)", as in the abstract (row "56" of the table above).
- Appendix E: "the 66 models with the copy and the 255 models without it" now says that these counts include 4 Scene models (66 + 255 = 321; the correlations use 317; row "635" above).
- "arms" is now "models" (three places). The latent action of the transplant test is written $u_A$, as $u$ in the main text. HILP and T2G are expanded at first use.
- "My account relies on that route." (Related Work) now names the route: the gradient through the state input, which GRASP stops.
- "Its plans need low-level moves that the agent cannot make as often as plain's do." is now "..., at least as often as the plans of plain do." (31% against 24% of subgoals reached).
- Layout: the table of reduced-data heads stands in its subsection; a page break before Appendix I keeps the tables of Appendix H out of its lists.

## 20 Dec: plain-prose pass

Scope: the prose of main.tex (main text and appendices) and the author's prose in agent_log.tex were rewritten to the user's pre-prompt of 19 Dec (STYLE_DELIVERABLES.md, Section 0). Backups: `report/history/main_before_plainprose_dec20.tex` and `report/history/agent_log_before_plainprose_dec20.tex`. No number was changed or added. The graveyard was not touched.

New definitions at first use (main text): "off-data change" (Section 1), "gradient route" (Section 1, Mechanism item), "filed" prediction (Section 4), "latent gap" (Section 4), "head" for a learned distance network trained on one model's latent states (Section 8).

Number check (`scripts/style_diff_check.py`, old = the backup above): no token occurs more often in the new text. Two tokens occur once less:
- "70.7": the cut sentence 5 below. The value stays in Appendix G (Table 3 and its list).
- "1": the "1" of "Level 1" in the cut sentence 8 below. Not a result.
Cite keys, labels, the 22 provenance comments and the red TODO marks (3 in main.tex, 2 in agent_log.tex) are unchanged.

Cuts made to keep the main text near page 9 (each is the old text, word for word):
1. Section 2 (end of "Residual Predictors in World Models"): "Three methods have a similar name and a different idea (Appendix~\ref{app:setup})." Appendix C, "Methods with a Similar Name", still holds the three methods.
2. Section 2 ("Off-Data Actions in Planning"): "I compare with its published Push-T number (Section~\ref{sec:normal})." Section 6.1 makes the comparison.
3. Section 2 (end of "Off-Data Actions in Planning"): "These methods change the action space, the subgoal or the cost." and "I change how the predictor carries a change of the state." The four differences of the setting stay at the end of the first paragraph of Section 2.
4. Section 1: "I describe both changes and their combined result on far goals as shared context."
5. Section 1: "The companion project presents them as alternatives to its loss."
6. Section 1: "I use the word \emph{realism} in two senses, which I keep apart." and "I define the following two terms." These two are replaced by one sentence: "I define the following two senses of the word \emph{realism}."
7. Section 3 ("Level 2"): "Both models share this recipe." Section 1 states that both models use the same network, loss, data and planner.
8. Section 3 ("Planning at Level 2"): "Level 1 then searches real actions toward that subgoal, as described above."
9. Section 3 (end of "Experimental Set-up"): "Appendix~\ref{app:setup} gives the compute and the figure scripts."
10. Section 4 (end of the paragraph on the filed test): "I report the keep share rather than that account."
11. Section 5.2 (last sentence): "Plan realism remains an open problem (Section~\ref{sec:limits})." The first item of Section 9 says the same.
12. Section 6.3 (last sentence): "Note that these far-goal numbers use one training seed." The Seeds item of Section 9 and the caption of Figure 4 say the same.
13. Section 6.5: "LeWAM with its learned goal-conditioned policy solves 70.7, and thus I list it in a separate group." Appendix G and Table 3 say the same.
14. Section 7.1: "Where adding the route falls short of \resid, I report that and keep the test as verification."
15. Section 7.2: "Table~\ref{tab:cem} (Appendix~\ref{app:figures}) shows every CEM result." The items of Section 7.2 still point to Appendix I, and Appendix I points to the table.
16. Section 9 (last line): "Appendix~\ref{app:figures} lists the pending experiments and the experiments that are not run."

Status after these cuts: the main text still ends on page 10 (about 9 lines over: Conclusion items 3 to 5, Individual Contributions and Code). Fitting it on page 9 needs about 10 more lines, which would bring the total cut to about a third of a page. Following the brief, I stopped and proposed the further cuts to the main session instead of making them.

Second round, on the main session's instruction (same day). Each step was followed by a rebuild.
1. Layout, no content lost. Added `\flushbottom`, `\clubpenalty=50` and `\widowpenalty=50` (the class defaults are `\raggedbottom` and 150), and `beginpenalty=0,midpenalty=0` in `\setlist`. LaTeX can now break inside list items, and the 3 to 4 line gaps on pages 3, 4 and 7 are gone. Font size, margins, line spacing and figure sizes are unchanged. After this step, the main text still ended on page 10 (about 6 lines over).
2. Cuts that repeat other places (old text, word for word, as it stood after the first round; the wording before the plain-prose pass is in brackets):
   - (b) Section 7.2: "The CTWM paper \cite{hauri2026ctwm} reports small and mixed gains from the residual form under CEM with SIGReg, but consistent gains with its full method (which adds the log-determinant regularizer)." [Before: "CTWM \cite{hauri2026ctwm} reports small and mixed residual gains under CEM with SIGReg, but consistent gains with its full method (log-determinant regularizer)."] Section 2 states CTWM's small and mixed gains under SIGReg and the parts of its full method, including the log-determinant regularizer.
   - (c) Section 9: "Blocking the route can be a stronger change than a return to \plain: in Push-T, success with the route blocked falls below the success of \plain. The Push-T erase test is not comparable, because its pool of real states is small (594)." [Before: "... in Push-T it falls below \plain. ..."] Section 7.1 states that blocked Push-T falls below the 39 of plain. The caption of Figure 5 states that the Push-T erase test is not comparable and gives the 594.
   - (d) Section 9: "I have not explained why the added change of the residual predictor shrinks for oversized latent actions."
   After this step, the main text ended on page 10 by one line (Code).
3. Move. In Section 7, the paragraph "Properties Against Success Across Models" was: "The two properties track success only weakly. Over 317 trained top levels in four environments, the keep share and the extra move correlate with success at Spearman $|\rho| \le 0.50$, mostly because of the split between models with and without the copy. Within each group, the sign of the correlation is inconsistent and sometimes reversed (Appendix~\ref{app:corr}). Thus the value of a property alone does not rank the models, and I use interventions instead." It is now one sentence: "The two properties track success only weakly across the trained top levels, and thus I use interventions (Appendix~\ref{app:corr})." The first two sentences (with 317 and $|\rho| \le 0.50$) now stand in Appendix E, before "The relation is weak to moderate." Appendix E already stated the last two sentences in nearly the same words: "Inside the groups, the relation is inconsistent: ..." and "Thus the properties describe what the copy does, but the value of a property alone does not rank the models. For this reason I use interventions."
   After this step, the main text ends on page 9.

Definition added (Section 5.2): "median nearest-neighbor ratio of the chosen latent actions (the distance to the nearest latent action in the stored set, divided by the median nearest-neighbor distance between real latent actions)". Source: `jobs/04_problem/hijack/hijack_analyze.py` (`nn_ratio_median = median(nn) / med`) and `jobs/04_problem/hijack_prediction_dec9.md`, item 2 ("per planned z, nearest-queue distance / median real-vs-real nearest-neighbour distance"). As row 333 notes, the reported 25x and 34x are means over tasks of the per-task median. The sentence in the report does not say this.

Final number check: no token occurs more often in the new text. Four tokens occur once less: "70.7" (cut 13; still in Appendix G), "1" (the "Level 1" of cut 8), "594" (cut (c); still in the caption of Figure 5) and "2026" (the cite key hauri2026ctwm in cut (b); the key is still cited elsewhere). No cite key, label, provenance comment or TODO mark is missing.

## 22 Dec: prose rewrite in the author's voice
- The whole report (main text, appendices, Agent Log) was rewritten for voice only, at the author's request, to match the author's DL summary and talk script. The version before it is `history/main_before_dec22_style_rewrite.tex` and `history/agent_log_before_dec22_style_rewrite.tex`.
- Check (`scripts`-style comparison, numbers, references, citations, labels, figures, `\texttt` names and environments, old against new): 0 differences in `main.tex` and 0 in `agent_log.tex`. Words: main.tex 12,577 to 12,592; agent_log.tex 2,046 to 2,049. Every table body is unchanged.
- The main text ends on page 9, the references start on page 10, and the Agent Log starts on page 12. The PDF has 24 pages.
- The idea graveyard is no longer part of the PDF (`graveyard.tex` stays in the repository). The author works alone: title block and contributions paragraph say so; "The team's work" in the Agent Log is "My work".
- Open: two red notes in the Agent Log for the author; the sentence "The course staff have access to it" (the repository has no collaborator yet).

## Dec 22 (afternoon): format pass against the 15 example reports

- Main text shortened from about 6,900 to about 5,200 words and rewritten as paragraphs. Every detail that left the main text is in the new appendix section "Details Omitted from the Main Text" (`app:omitted`). The number checker against `history/main_before_dec22_format_match.tex` reports no missing number; the only differences are the old figure widths and one list marker.
- Returned to the main text after the pass, as they are limits or negative results: the scope sentence on the companion project, "the residual model is not more accurate", the filed prediction with its "fail" verdict, Scene 12 to 12 for the added route, the erase control on plain (66 to 75), the Cube values 0.78 and 0.38, and the far-goal sentence in the conclusion.
- The Push-T baselines table moved from the appendix to Section 6.5 (cells unchanged; two row labels shortened; the note "file not located" moved to the caption).
- New Table 1 (`tab:envs`) places existing numbers side by side for six environments: single-level values from `tab:single` (training seed 42) and H-JEPA values from Figure 4a. No new run.
- Figures 1, 3, 4 and 5 redrawn from the same data with a shared style (`scripts/figstyle.py`); Figure 1 now has a block diagram of each predictor. The label "a real move" in Figure 3a became "(dashed line)" in the panel subtitle.
- Layout changed to two columns for the main text and one column for the appendices. The single-column version is `history/main_dec22_single_column.tex`.
- Heading "Far Goals" became "Far Goals and Variable-Length Training".

## Dec 22 (early afternoon): figures from the talk, and the baseline plan

- Figure `fig:demo` now shows the last frame of each run of AntMaze Task 30 (`figures/trajectories.pdf`), in place of the four-frame strip. The appendix note on the four columns of the strip still describes the video (`scripts/demo_video`).
- New figure `fig:failures` (`figures/failures.pdf`): a move through a wall and a plan that loses progress, AntMaze Task 35, chosen by the rule in `scripts/demo_video/RULE_failure_task.md` that was written before the scan. Panel (b) shows progress that is lost inside one plan. This is a different measure from the 24% of new plans that reverse the previous plan, and the caption gives its own share (5.2% of plans).
- New figure `fig:levels` (`figures/keep_by_level.pdf`): the keep share at push 0.1 at level 1, level 2 and level 3, the figure of the Dec 10 talk redrawn from `collapse_dec10_<env>_{l1,up}.json` (copied to `data/keep_by_level.json`). Medians over FourRoom, AntMaze, Push-T and Cube: plain 0.59 / 0.15 / 0.09, residual 0.89 / 0.86. Level 3 exists for the plain model only.
- Check of the three talk slides and their notes against the report: every statistic is in the report. One was missing and is added, namely the median keep share of the residual model in AntMaze (84%, next to the mean 81%). One slide value differs from the report: the slide shows FourRoom residual 100, and the report gives the mean over nine runs, 99.
- The file name `collapse_prediction_dec10.md` is back in the report (appendix of omitted details).
- Baselines. Two arms that I submitted at 12:45 (inverse-dynamics term with SIGReg on the latent action; SVReg) were rejected by the author and cancelled at 12:55 before any evaluation. Four published remedies were approved at about 13:00: AWM, ACID, GRASP and Skill-JEPA. Their hyperparameters are fixed in `docs/baselines_spec_dec22.md`, and the predictions are filed in `docs/baselines_prediction_dec22.md` (13:03, before any run).

## Dec 22 (afternoon): appendix shortened at the author's request

The author read the PDF and wrote "appendix way too long". Appendices B to I (`appendix.tex`) were shortened by moving text into five files in `docs/`. Nothing was deleted outright, apart from the repetitions listed below. The long version is kept verbatim in `report/history/appendix_long_dec22.tex` (copy of 14:43).

Size.
- Words of `appendix.tex` (`wc -w`, which counts table markup): 9,554 before, 5,362 after. The count after includes about 450 words that came in from the main text at 15:25 (see "Passages that came in from the main text").
- Pages of Appendices B to I: about 13.5 before (pages 15 to 28 of the PDF of 14:18), about 7.3 after (from 70% of page 15 to the first lines of page 23, PDF of 15:33). Before the passages from the main text came in, the shortened appendix took about 6.9 pages.

Order. The appendices now follow the order in which the main text first cites them, and each one opens with one or two sentences that state its purpose and the section that it supports.
- B Experimental Set-up Details (letter unchanged).
- C Additional Results, Tables and Figures (was H).
- D Properties Against Success Across Models (letter unchanged).
- E The Transplant Test (was C).
- F Alternative Explanation: Better Prediction (was E).
- G Baselines (was F): G.1 Published Remedies (was F.1), G.2 Push-T Baselines: Settings and Checks (new heading over the former opening list of F), G.3 Compute Comparison with ID-WM (was F.2).
- H Learned Distances (was G; H.1 to H.3 were G.1 to G.3).
- I Details Omitted from the Main Text (letter unchanged).

Moves to `docs/` (what, from which appendix section in the old letters, to which file).
- Old I, the whole section, item by item in the same order: to `docs/details_omitted_from_main_text.md`. The text was copied from the live file at 15:27:38, with the three items on Figure 5 as the other writer had left them. The report keeps one paragraph of two sentences under the same heading and label.
- Old F.1, the four displayed equations, the bullet lists of settings, the complete numbered lists of differences (7, 4, 5 and 5 items, same numbers), the note on the first AWM fine-tunes and the notation sentence: to `docs/baselines_differences_dec22.md`. The report keeps one paragraph per remedy with the settings and the main differences.
- Old G.1, results 3 and 4 of the list (reliance on the learned distance, tasks solved with QRL): to `docs/learned_distance_details.md`.
- Old G.2, results 2, 4 and 5 of the list, the sentence "For reference, ..." and the table "QRL Heads Trained on Reduced Data": to `docs/learned_distance_details.md`.
- Old G.3, the item "Also filed (E2)", the result items "FourRoom far", "Cube", "AntMaze ...", "E2", the closing sentence on the reduced-data cells, the table "E1 and E2 for the Residual-Only Cells" and the table "Filed Predictions and Outcomes for the Residual-Only Cells": to `docs/learned_distance_details.md`. The last table was on the keep list of the plan and moved because the appendix was still above 6.5 pages.
- Old C, the subsection "Definitions and Rule": to `docs/transplant_test_details.md`.
- Old H, the first item of "Residual Lower Level" (AntMaze and FourRoom), the first item of "CEM Results by Training Seed" (training seed 43), two sentences of the caption of the CEM table (the ratios 1.53 and 2.5 of single training seeds, which the main text no longer states) and the paragraph "Pending Experiments": to `docs/additional_results_details.md`.

Sentences cut as repetitions.
- Old F, opening: "Among the methods that I ran that plan with a world model alone, the H-JEPA planners solve the most Push-T tasks." It repeats the same sentence of Section 8 of the main text.
- Old F.1, opening: "Every remedy acts on \plain\ at level 2 (training seed 42), and level 1 is unchanged." It repeats "I apply each remedy to \plain\ at level 2 (training seed 42) with the settings of its paper, which I filed before the runs, and level 1 is unchanged" of Section 8.
- Old D: "I thus use interventions." It repeats "thus I test the account with interventions" of Section 7.
- Old D, a clause: ", mostly because of the split between models with and without the copy". It repeats the sentence "Most of it comes from the split between the 66 models with the copy and the 255 models without it" of the same paragraph.
- Old G.3: "Models. The \resid\ and \plain\ top levels use training seed 42, planner seeds 42/43/44 and 50 tasks." It repeats the caption of the table "Learned Distances by Top Level".
- Old G.3: "The pending cell is \resid\ + T2G in FourRoom at standard goals, where planner seed 42 is complete (100) while planner seeds 43 and 44 are not." It repeats the same caption and the cell marked "pending".

Sentences changed in place (no number and no claim changed).
- Old H, "Reacher at the Hard Tolerance": the paragraph is now "Single-Level Models". Its last sentence "The residual model does not help in Reacher." now stands at the start as "The residual model does not help in Reacher at the hard tolerance."
- Old F.2: the sentence "Thus H-JEPA with \resid\ reaches a similar success with 6 to 11 times fewer forward passes of the world model." now opens its paragraph without "Thus". "SEM" is written out as in the former main text.
- Old G.3: the verdict of the filed rule is a paragraph and no longer a list item.
- Old C: the lone heading "Summary and Result" is removed.
- Figures "Properties Against Success Across the Trained Top Levels" and "Open-Loop Error of the Top Level" moved from old H into their own appendices (D and F).
- The remedy paragraphs do not describe what each remedy optimizes, as Section 4 of the main text describes it. The original descriptions are in `docs/baselines_differences_dec22.md`.

Passages that came in from the main text (flow pass of the main text, 15:25), verbatim apart from the notes.
- Table "Baselines on Push-T" (`tab:baselines`): G.2, after the list, with `[!htb]` and `\small`.
- Three sentences on the seeds behind each result: B, paragraph "Seeds Behind Each Result".
- Values of Figure 2 and the task of Figure 3: C, two paragraphs.
- Scene at 80-step goals: C, with one joining sentence that restates the Scene result of Section 6.1.
- Four sentences on the residual lower level: C, before "The following values complete ...". "The change above" reads "The change of Section 5", and "Table ... in Appendix ..." reads "Table ...".
- G.3 points to Section 8 and holds every number of the former main-text paragraph on ID-WM.
- Data file of Figure 5a and the sentence removed from the conclusion: added to `docs/details_omitted_from_main_text.md`, as Appendix I now only names that file.

Layout.
- The forced page break before Appendix B is removed.
- The table of G.1 is scaled to the width of the text (it was 15.6 pt too wide). The marker lines and the rows between them are unchanged.
- `\appendixfloatbarrier` (defined at the top of `appendix.tex`) starts a new page before an appendix only if a table or figure is still waiting for its place.

Numbers of tables and figures in the PDF of 15:33.
- Main text: Table 1 (environments), Table 2 (published remedies, was Table 3).
- Appendix: Table 3 single-level models (was 10), Table 4 lower level (was 12), Table 5 CEM (was 11), Table 6 transplant test (was 4), Table 7 remedies with seeds (was 5), Table 8 Push-T baselines (was Table 2 of the main text), Table 9 learned distances (was 7). Old Tables 6, 8 and 9 are in `docs/learned_distance_details.md`.
- Figure 8 single-level models (was 9), Figure 9 properties against success (was 8), Figure 10 open-loop error (was 11).

Changes that other files now need (not made here).
- `main.tex`, Section 8: "Appendix~\ref{app:remedies} gives the equations, the settings and every difference from the papers." should read "Appendix~\ref{app:remedies} gives the settings and the main differences from the papers, and \texttt{docs/baselines\_differences\_dec22.md} holds the equations and every difference."
- `main.tex`, Section 9: "gives the definitions and all values" should read "gives the definitions and the main values".
- `agent_log.tex`, A.3: "Appendix~\ref{app:remedies} lists the remaining differences from each paper." should read "Appendix~\ref{app:remedies} lists the main remaining differences from each paper, and \texttt{docs/baselines\_differences\_dec22.md} lists all of them."
- `README.md`, `report/README.md`, `jobs/README.md`, `jobs/05_method/README.md`, `jobs/06_results/README.md`, `jobs/06_results/remedies/README.md` and `docs/WALKTHROUGH.md` name appendix letters and numbers of tables and figures. They need the mapping above (letters C to H, Tables 2 to 12, Figures 8 to 11, sections of the main text).

Checks.
- Every `\ref` of `appendix.tex` (43) points to a label of `main.tex`, `agent_log.tex` or `appendix.tex`, and no label is defined twice.
- The compile of 15:33 has no error, no undefined reference and no overfull box from `appendix.tex`.
- A script compared the numbers of the moved text with the numbers in the five `docs/` files, and none is missing.
- Not checked: the five `docs/` files as rendered on GitHub.

## Dec 22 (evening): moves, cuts and layout changes

This section records every entry of the working record of the passes of 22 Dec that made room in the main text for the figure of the published remedies, for the far goals and for the context that the terms now carry.
Each entry gives the sentence or the item, the place where it is now, and the reason.
The section, figure, table and appendix numbers in an entry are those of the report at the time of the entry.
At the end of the evening, the submitted report has the following numbers. Figure 8 is the comparison with the published remedies, and Figure 9 is the open-loop error (Appendix B.1). Table 1 is in Appendix B, Tables 2 and 3 are the tables of the remedies in Appendix C.1, and the table of the Push-T baselines is in Appendix C.2.
In the entries without a time, the appendix letters C, G.1 and H are letters of the long appendix of that time. The extended appendix (`appendix_full.tex`) has the same letters for these parts.
I compared each entry with the main text of 19:12 and with the two appendix files as they stood at about 19:35. Every sentence that an entry quotes as removed from the main text is absent from it, aside from the one sentence that the list marks.

### Entries without a time (earlier on 22 Dec)

- Cut from the main text: "Both projects also use a set of learned goal distances, which I use only to determine whether the dynamics realism of the residual predictor still matters once the planner's objective is learned (Section~\ref{sec:learneddist})." Reason: the sentence announces a result that is now one sentence. The result is stated in Limitations and in Appendix H.
- Cut from the main text: "Skill-JEPA \cite{coddou2026skilljepa} and ACID \cite{seo2026acid} are further remedies for off-data plans, which I describe in Section~\ref{sec:motivation} and compare with the residual predictor in Section~\ref{sec:remedies}." Reason: the sentence repeats Section 4, and both keys stay cited in Section 4.
- Moved to Appendix B (set-up): "The controller executes the first action of the best sequence and plans again." Reason: it is a standard detail of model-predictive control. At about 19:35 the extended appendix holds this sentence in the item "Control at level 1", and the short appendix does not hold it.
- Cut from the main text: "This effect is stronger at higher levels, where the planner searches over latent actions that are not tied to real actions." Reason: it repeats the finding sentence of the same paragraph, which says "and less at higher levels".
- Cut from the main text: "I then examine the plans of \plain\ in real tasks." Reason: it repeats the opening of the section.
- Cut from the main text: "This is consistent with the third part of the account at the start of this section." Reason: the account was formed after this result (flow audit).
- Cut from the main text: "The account of Section~\ref{sec:why} needs only a plan of several predicted steps." Reason: it is an aside.
- Moved to Appendix G.1: "The settings and the main differences from the papers are given in Appendix~\ref{app:remedies}, and the equations and every difference are given in \texttt{docs/baselines\_differences\_dec22.md}." Reason: the caption of Table 2 points to Appendix G.1, which names the file in `docs/`.
- Cut from Limitations: "The CEM test is incomplete, as it covers FourRoom only, its third training seed has a partial \resid\ run, and Push-T and Cube were not run." Reason: both facts are stated in Section 7.2.
- Moved to Appendix C (additional results): "In Scene (80-step goals, one seed), success goes from 12 to 12." Reason: these goals appear nowhere else in the main text. Note that the main text of 19:12 holds this sentence in Section 7.1, in the item on the route that is added to plain. The extended appendix also holds the value.
- Cut from a caption: "Each panel shows the last frame of the run." Reason: it is a detail of the caption.
- Moved to Appendix C, where the table and its sentence are: "A residual lower level does not add to a residual top level (Table tab:lower in Appendix C)." Reason: it is a pointer to a result of the appendix.
- Moved to Appendix H (learned distances), with three sentences reduced to one: the paragraph "Interaction with a Learned Goal Distance" (label `sec:learneddist`). Its sentences were "A further way to help the planner is to replace the latent goal distance with a learned one, such as QRL's quasimetric \cite{wang2023qrl} or T2G \cite{yu2026t2g}.", "As the residual predictor makes the dynamics more realistic off the data (Section~\ref{sec:fix}), I expected that it would make a learned distance more trustworthy, and I filed three predictions before the runs (one training seed)." and "None of the three predictions is confirmed (the definitions and the main values are given in Appendix~\ref{app:residheads}), thus I do not find that the residual predictor makes a learned distance more trustworthy." Reason: it is a negative side result.
- Moved to Appendix G.1: "It fine-tunes the trained model for one epoch on adversarial inputs, meaning that each state and each latent action is moved inside a small box in the direction that raises the prediction error most." Reason: the sentence says how AWM works, and Section 4 keeps the failure that AWM names and its cost.
- Moved to Appendix G.1: "It treats the intermediate states as free variables that the dynamics constrain softly, it adds noise to these states during the search, and it stops the gradients through the state inputs of the model." Reason: the sentence says how GRASP works. Section 4 keeps its cost, and Related Work says that GRASP stops the gradients through the state inputs.
- Cut: "In the last row, the predictor is changed and no remedy is used." Reason: the label of the row says it.
- Layout of the title block: "Code. URL The repository is private. The course staff have access to it." The title block keeps the same words, joined with "and".

### About 17:08: moves that make room for the figure of the remedies and for the new sentences on Skill-JEPA

- Related Work, paragraph "Off-Data Actions in Planning" (two sentences): removed from the main text, and nothing is lost. The first sentence ("Optimizers exploit the errors of learned models", with the citations of Boney 2019 and Trabucco 2021) now sits in the Introduction, where the term model exploitation is defined with the same two citations. The second sentence ("HWM clips latent actions to the 2nd to 98th percentile of the training latent actions, and H-JEPA uses the same box") repeats Section 2, paragraph "Planning at Level 2", which cites HWM for the same box.
- Section 2, Experimental Set-up: "Four of the nine FourRoom residual runs stopped after 46 to 49 of their 50 tasks, and I report them over the tasks that they finished." It moved word for word to Appendix B, paragraph "Seeds Behind Each Result". Reason: Section 6.1 still says that residual runs are partial, and its pointer now names Appendix B. Note that at about 19:35 this sentence of the appendix reads "Two of the nine residual runs in FourRoom stopped after 47 and 49 of their 50 tasks, and I score them on the tasks that they finished.", and Section 6.1 says that two residual runs are partial.
- Section 5.1, Reversed Plans: "I use these logged CPU runs only to describe the planner, and I do not use them to compare success." It moved word for word to Appendix B, paragraph "Seeds Behind Each Result". Reason: the sentence qualifies the planning logs, and Appendix B is where the main text sends the reader for the runs behind each result.
- Section 8, Other World-Model Planners on Push-T: "Note also that my re-implementation of ID-WM does not reproduce the paper (Appendix~\ref{app:baselines})." It was removed from the main text. At that time Appendix C.2, paragraph "ID-WM", stated it with the numbers (10, 10 and 0% compared with 90, 60 and 50%). Reason: the main text pointed to Table 4 (the Push-T table) in Appendix C, where the row of ID-WM and this paragraph were. The entry of 19:25 below moves both to the extended appendix.
- Conclusion, paragraph "Individual Contributions" ("I worked alone on this project. The division of work between the agent and me is given in the Agent Log (Appendix A)."): removed as a paragraph. The title block now reads "individual project ... Track: Agent (the Agent Log is Appendix A)". Reason: the title block already said "individual project", and the Agent Log states the track and holds the subsection "Tooling and Division of Work".
- Limitations: "The correlations across models are weak and mostly between groups (the extended appendix), thus I do not claim that either property predicts success within a group." It moved to the extended appendix, section on the correlations. Reason: Section 7 keeps the statement that the two properties correlate only weakly with success across the trained top levels, with the pointer to the extended appendix, and that the account is therefore tested with interventions.
- Section 4: "An inverse dynamics model, which I fit on real transitions, infers the latent action between two consecutive imagined states, and the cost is the squared distance between this inferred action and the planned one." It moved word for word to Appendix C.1, paragraph "ACID", as its first sentence. Reason: Section 4 keeps what ACID adds ("a cost for imagined moves that the planned action does not explain") and its cost ("a second model, which the planner must evaluate at every step of its search").
- Section 6.2: "The length loss is the subject of my other course project (Section 1), where overlap with this project is not permitted, thus I only report its results briefly." It was removed from the main text. Reason: the last paragraph of the Introduction states that the companion project studies the length loss and that the question, the experiments and the claims of this report concern the residual predictor only. The next sentence now starts "I include its results because ..." (it was "I include them because ...").

### About 17:40: further moves for the figure with seven rows

- Section 8: "In Cube, its three planner seeds are all above those of residual (62 to 72 compared with 48 to 60)." It was removed from the main text. Reason: the figure of the remedies draws the three planner seeds of every bar, and the appendix table of the remedies lists them (Skill-JEPA 72/64/62, residual 52/48/60).
- Section 8, paragraph "Other World-Model Planners on Push-T" (three sentences): moved word for word to Appendix C.2 "Push-T Baselines", after its first sentence. The main text keeps one sentence, which names LeWAM as the method that solves the most tasks and points to Appendix C. Reason: the table of this comparison was already in Appendix C.2.
- Layout: the page margins went from 0.72 in to 0.70 in on all four sides.

### About 17:52: moves after the figure got its seventh row

- Caption of the figure of the remedies: "Each remedy is applied to plain at the top level with the settings of its paper, aside from the differences that Appendix C.1 lists, and the gray text names the cost that it adds." The caption now reads "The gray text names the cost that each row adds, and Appendix C.1 lists the settings and their differences from the papers." Reason: the text of Section 8 states the removed clause ("I apply each remedy to plain at level 2 (training seed 42) with the settings of its paper, and level 1 is unchanged.").
- Caption of the figure of the remedies: "The values of plain and residual differ from those of Table 1, which are means over three training seeds." It moved word for word to the caption of Table 2 (Appendix C.1). Reason: the caption of the figure keeps "(training seed 42)".
- Section 8: "We also observe that GRASP solves fewer tasks than plain in AntMaze and in Cube (26.0%(150 steps) and 25.3%)." It moved word for word to the paragraph "GRASP" of Appendix C.1. Reason: the figure shows both values. Note that at about 19:35 this sentence of the appendix also names Push-T (26.7%) and the values of plain.
- Layout: the declaration of Figure 4 moved from the end of Section 3 to the place after the first paragraph of Section 4, as the column of page 4 had gaps. No text changed.
- Section 10 (Limitations): "I also do not find that the residual predictor makes a learned goal distance, such as QRL's quasimetric \cite{wang2023qrl} or T2G \cite{yu2026t2g}, more trustworthy, as none of the three hypotheses that I tested is confirmed (one training seed, \extapp{app:residheads})." It was removed from the main text. The extended appendix (section on the learned goal distances, label `app:residheads`) holds this result and keeps this sentence. Reason: the page limit after the seventh row of the figure. The result is a side result on learned goal distances, and no other sentence of the main text uses it.
- Layout: Figure 7 (causal tests) is included at 0.72 of the text width (it was 0.78).
- Layout: Figure 6 (success) is included at 0.80 of the text width (it was 0.86), and Figure 1 (schematic) at 0.84 (it was 0.90).

### About 18:05 and later

- About 18:05, after the cells of AWM in AntMaze and of ACID in FourRoom arrived. Section 8: "Note that ACID and GRASP act only when the top level plans, which is once per task in Cube and in Scene (Appendix C.1)." It was removed from the main text. Appendix C.1 states it in two sentences ("ACID and GRASP act only when the top level plans." and the sentence with the counts per environment). Reason: the page limit, as the two new sentences on AWM in AntMaze and on ACID in FourRoom needed the room. The caption of the figure points to Appendix C.1 for the settings and the differences from the papers.
- Layout (18:17): the space around floats went from 8pt to 6pt. The space above section headings went from 2.0ex to 1.7ex and the space below them from 1.0ex to 0.9ex. The space above subsection headings went from 1.6ex to 1.3ex and the space below them from 0.6ex to 0.5ex.
- Layout (18:50), title block: 3.0em less space above the title, 0.6em less below it, 0.5em less above the date line and 1.0em less below the title block.
- Moved (19:08) from Section 7.2 of the main text to the new subsection "Open-Loop Error of the Two Models" of Appendix B: the figure of the open-loop error (label `fig:errgrowth`) and two sentences, "I measure the open-loop error of the top level after one to six segments, with the model's own outputs fed back, relative to a baseline that predicts no change." and "Scene has one training seed, and Push-T uses 125 validation windows, compared with 2,800 to 4,000 elsewhere." Reason: room for the words that the context pass adds. The main text keeps the result and points to the figure in the appendix.
- Moved (19:12) from Section 6 of the main text to the start of Appendix B: Table 1 "Tasks solved (%) in all six environments" (label `tab:envs`), unchanged. Reason: room for the words that the context pass adds. Figure 6a shows the H-JEPA rows, and the text of Sections 6.2 and 6.3 states the values of the other rows that it uses.
- Layout (19:14): the captions are set in the small font size (package `caption`, `font=small`). No caption text changed.
- Moved (19:25) from Appendix C.2 of the short form to the extended appendix only, which already held them: the paragraph "ID-WM" (failed reproduction), the table row "ID-WM, re-implemented (paper: 50) & 0 (0/10)" with its note on the protocol, and the table row "LeWM + CEM, residual, horizon 15 & 12 (seed 42)" with the note "I have not located its result file". Reason: the short appendix keeps only what a claim of the main text needs, and a value without a located result file does not belong in the PDF. One sentence in C.2 points to the extended appendix.
- Cut (19:25) from the paragraph "Seeds Behind Each Result" of Appendix B: the clause "and the tests of the learned distances use one training seed". Reason: the main text no longer reports these tests, and the extended appendix states their seed.
- Changed (19:25) in Appendix C.1, paragraph "GRASP": the clause "and I set the rule for the two budgets before I read any GRASP result" is replaced by the rule itself (750 steps where that run has finished, and 150 steps otherwise). The time order stays recorded in `docs/baselines_prediction_dec22.md`.
- Changed (19:34) in `appendix.tex`: 17 style items of chunk D of the style pass were applied. They split sentences and unpack stacks of nouns, and no number changed. Three items of chunk D did not apply, as their sentences were already rewritten or moved (the task of Figure 3 and ID-WM).
- Changed (19:38) in `appendix.tex`, caption of the far-goal table: two sentences were added on the dates of the rows and on the control row of plain with the final code at five cells in AntMaze. The table script gained this control row (tag `ant_l2_seg_d5_b22plain`).
- Added (19:40) in `appendix.tex`, Appendix C.1: one sentence that points to the far-goal table (Table 3), as no sentence referred to this table before.

- Changed (19:50), Figure 2 (`figures/keep_by_level.pdf`): a dashed line over the level-2 bars gives the share that the plain level-2 predictor preserves of a difference between two real states (0.66, the median over FourRoom, AntMaze, Push-T and Cube). The values per environment are in `report/data/keep_on_real_pairs.json` (AntMaze 0.587). The bars and the dots did not change. The caption of Figure 2 is the author's text, and the author adds the sentence on the line.
- Changed (19:57) in `appendix.tex`, Appendix C.2: one style item of the second reader. The first sentence now starts with "I compare" and cites the table in parentheses. No number changed.
- Changed (20:01) in `appendix.tex`, Appendix C.1, paragraph "GRASP": FourRoom was added to the sentence on GRASP and plain (27.3% compared with 67.3%), as the FourRoom run with 750 steps finished at 19:57.
- Added (19:58): the extended report (`report/report_full.pdf`, built from `full.tex`, `agent_log_full.tex` and `appendix_full.tex`). Its main text is the main text of the submission, and its appendix keeps the blocks that this record lists as moved to the extended appendix.

### About 21:03: the progress claim of Section 3, the five-cell control, the DROID table, the cuts of the author's rewrite and the new names

- Replaced in Section 3: the claim "each plan predicts a median of 9% and after 35 plans the gap has shrunk by 8%". It came from a re-run of one task (task 30). The new claim uses all 31 tasks that plain fails in one run (the planner log `l2o_fixed2_fd2_p42.jsonl`, training seed 42, planner seed 42). Each plan of plain predicts a median of 31% of the latent gap to the goal (961 pooled plans). Over the 31 plans of an episode the latent gap shrinks by a median of 12%. In 30 of the 31 tasks one plan predicts at least as much progress as the whole episode achieves. Source: `jobs/04_problem/predicted_vs_real_progress.py` and `jobs/04_problem/predicted_vs_real_progress.json` (category B). The script reproduces the stored JSON file exactly.
- Added to the appendix: the five-cell control in AntMaze. Plain was evaluated again with the final code at five maze cells and solves 12.7% of the tasks (planner seeds 8/16/14). The run of 2 December solves 8.7% (8/10/8). 140 of the 150 tasks have the same outcome in both runs (2 tasks are solved only in December, and 8 tasks only in the control). The rows of the residual predictor and of residual + length loss at five cells were not evaluated again, as the GPU queue gave a start estimate of 29 December (sbatch --test-only at 20:33). Source: `report/data/baselines_dec22.json` (keys `plainchk` and `plain`, then `far` and `ant5`), and the `metrics.yaml` files of `l2o_fixed2_fd2/ant_l2_seg_d5` and `l2o_fixed2_fd2/ant_l2_seg_d5_b22plain` for the counts per task.
- Added to the appendix: the table of the four remedies on DROID (Table 4), with the device type of each row. The values are in `report/data/droid_remedies_dec22.json` and the rows in `report/tables/droid_remedies_rows.tex`. The settings and the differences are in `docs/baselines_differences_dec22.md`, section "DROID". The appendix claims no order of the methods on DROID, for three reasons. First, the plan of a clip depends on the type of device (plain with the final code gives 3.005 on an A100, 2.999 on an H200 and 2.952 on a CPU node). Second, the end distance of plain ranges from 2.81 to 3.31 over its three planner seeds. Third, over six training seeds the end distance of residual minus the end distance of plain is -0.188, with a 95% interval from -0.417 to +0.040.
- Cut from Section 3 by the author's rewrite: the training seed of the three-level model. The caption of Figure 2 still states it.
- Cut from Section 3 by the author's rewrite: "I also hypothesized that the next state becomes predictable from the action alone at higher levels. However, this does not hold at any level."
- Cut from Section 3 by the author's rewrite: the words "(the mean over the training seeds, shown by the orange lines of Figure 5a)".
- Cut from Section 3 by the author's rewrite: the words "which is about one in four".
- Cut from the caption of Figure 3 by the author's rewrite: the words "which a linear read-out places on the map".
- Cut from the caption of Figure 3 by the author's rewrite: "Over the 50 AntMaze tasks (training seed 42), 2.3% of the plans of plain (35 of 1,550) contain a move through a wall and 5.2% lose progress. Both occur only in the 25 tasks that plain fails." These two facts move to the paragraph of the appendix on the task of Figure 3.
- Note on the five cuts above. At 21:03 the copy of `report/main.tex` in this repository still holds these words, as the author's rewrite is not yet in the repository.
- Renamed on the evening of 22 December at the author's request: in the text and the figures of the report, the residual predictor at level 2 is now RH-JEPA, and the residual predictor with the length loss is now RLH-JEPA. No number changes. The documents in `docs/` and `jobs/` keep the names "residual" and "residual + length loss", and `README.md` gives the mapping in its section "Names".

### About 21:48 to 22:16: Section 4 per baseline, the second setting of Skill-JEPA, new result cells, six appendix sentences, the layout, the Conclusion and the Agent Log

This entry describes the report sources that the repository holds after the commit "Report: the author's rewrite of the main text with the names RH-JEPA and RLH-JEPA (state of 22:16)". The build of this state has 17 pages and no undefined reference, and its main text ends on page 9. The section, figure and table numbers below are those of this state. The entry follows the change list that the agent wrote for the author at 21:48, and it adds the changes between 21:48 and 22:16.

- Rewritten, Section 4 (Motivation): the section has one paragraph per baseline (AWM, Skill-JEPA, ACID and GRASP). Each paragraph states the problem that the baseline addresses, its fix and its cost. The agent wrote this section after the author said how each baseline must be described. The change list of 21:48 states that the four paragraphs were compared with the four papers (`agrawal2025traintest`, `coddou2026skilljepa`, `seo2026acid` and `psenka2026grasp`).
- Added, Section 8: two sentences on the second setting of Skill-JEPA. "Note that the gradient planner clips each latent action of Skill-JEPA to a box, which I compute from the latent actions of the training segments, as for plain. When I instead clip to the 2nd to 98th percentile of the standard normal prior of Skill-JEPA (±2.054 per dimension), Skill-JEPA solves 57.3% in Push-T, 72.0% in Cube and 52.0% in Scene (Table 2)." Reason: the author marked the earlier sentence as too vague. Source: the row "Skill-JEPA, box of the prior" of Table 2 (`report/tables/remedies_rows_full.tex`), with the planner seeds 60/58/54, 72/70/74 and 48/54/54. The sentence on Scene in Section 8 keeps the words "at its main setting", because this second setting solves 52.0% in Scene and plain solves 49.3%.
- New result, AWM at three doors in FourRoom: 0.0% (planner seeds 0/0/0), in Figure 8 and Table 3. Before, the cell was marked n.f., as two of its three planner seeds had finished (0/0). Source: `fourroom_l2o_fixed2_awm_fd2/cpu_c3/p{42,43,44}/metrics.yaml` on NYU Torch (50 tasks per planner seed).
- New result, AWM in Reacher: 100.0% (100/100/100), in Figure 8 and Table 2. Source: `reacher_l2o_fixed2_awm_fd2/reacher_l2_seg_o100/p{42,43,44}/metrics.yaml` from Cloud Bursting (50 tasks per planner seed).
- New result, GRASP with 750 steps per call in Reacher: 96.7% (96/98/96), in Figure 8 and Table 2. Source: `reacher_l2o_fixed2_fd2/reacher_l2_seg_o100_k750_grasp/p{42,43,44}/metrics.yaml` from Cloud Bursting (50 tasks per planner seed).
- Completed, the check of plain with the final code in AntMaze at standard goals: 43.3% over three planner seeds (48/44/38), in the last row of Table 2. Before, the row had two planner seeds (41.0%, 44/38). Source: `l2o_fixed2_fd2/ant_l2_seg_b22plain/p{42,43,44}/metrics.yaml` from Cloud Bursting (50 tasks per planner seed).
- Read again in the raw result files on the late evening: AWM in Reacher (100/100/100), GRASP with 750 steps in Reacher (96/98/96) and ACID in Reacher (98/100/98, `reacher_l2o_fixed2_fd2/reacher_l2_seg_o100_acid`). The three cells agree with `report/data/baselines_dec22.json` and with Table 2.
- Still open: Skill-JEPA has no result in Reacher (n.f. in Table 2), and RLH-JEPA was not run in Reacher. For this reason the words "in the runs that have finished" stay in three places of the main text.
- Added to Appendix B by the agent, six sentences in all. The author was told that each of them can be removed.
  - Paragraph "Task of Figure 3": the facts that left the caption of Figure 3 in the author's rewrite. 2.3% of the plans of plain (35 of 1,550) contain a move through a wall, and 5.2% lose progress. A linear read-out places the imagined states of the figure on the map.
  - Paragraph "Seeds Behind Each Result": the source of the reversed plans and their paired interval (the difference between RH-JEPA and plain is -7 points, with a 95% confidence interval from -11 to -3), and the statement that Figure 5a has one line per training seed. Section 5.1 of the author's rewrite had dropped them.
  - Paragraph "Seeds Behind Each Result": "Under CEM, one RH-JEPA run in FourRoom stopped after 10 of its 50 tasks, and I score it on these tasks." Section 7.2 of the author's rewrite had dropped this sentence, and the value +46.0 depends on that run.
- Not moved: no block moved between the main text and the appendix after the author's rewrite. At 21:48 the agent put back what it had moved or cut for the page limit. Sections 6.3 and 7.2, the hypothesis sentences of Section 6.2, Figure 4 and the planning times of GRASP are in the main text.
- Layout, body font: 9.5 pt in place of 10 pt, with a line spacing of 11.4 pt, and the other font sizes follow in proportion. This is the author's decision, and the comment in `main.tex` notes that the course sets no font size. With this font the main text ends on page 9. At 21:48, with 10 pt, the main text ended on page 10 and was 79 lines past the limit of nine pages.
- Layout, figure widths as fractions of the line width in the state of 22:16: Figure 1 (`schematic`) 0.66, Figure 2 (`keep_by_level`) 0.80, Figure 3 (`failures`) 0.80, Figure 4 (`trajectories`) 0.78, Figure 5 (`properties`) 0.94, Figure 6 (`success`) 0.62, Figure 7 (`causal`) 0.58 and Figure 8 (`remedies`) 0.96. The widths of the author's copy were 0.84, 0.85, 0.90, 0.90, 1.00, 0.80, 0.72 and 1.00. At 21:48 the widths of Figures 1, 6 and 7 were 0.75, 0.68 and 0.64, and the other five figures had their present widths.
- Layout, float spacing: the space between a float and the text is 4 pt in place of 6 pt (`\textfloatsep` and `\dbltextfloatsep`).
- Replaced, Section 11 (Conclusion): the author's new Conclusion. The agent changed one name in it. The author wrote "the gradient-based RLH-JEPA" in the sentence on the causal test, and the text says RH-JEPA, because the tests of Section 7.1 use the model without the length loss. The author was told.
- Rewritten, Appendix A (Agent Log, 22:12): the log follows the order of the three items that the course asks for. Its three subsections are "Tooling and Division of Work", "Where the Agent Failed" and "What I Diagnosed or Built by Hand, and How I Verified the Results". The agent that rewrote the log reports that every fact of the earlier form is kept. A new list "Code That I Read Myself" names six parts of the code that the author read in the repository: the kept share, a reached subgoal, a reversed plan, the erase test, the clip of the planner and the share of tasks solved. The paragraph "My Part" has one new sentence on the author's own rewrite of the main text: "On the last evening, I rewrote or edited each section of the main text by hand, aside from Section 4, which the agent wrote after I had said how each baseline must be described." The author was asked to confirm this sentence.
- Names in the figures and the tables: the legends say RH-JEPA and RLH-JEPA, and the axis label of Figure 2 and of Figure 5b says "kept share". The rows of Tables 2, 3 and 4 use the macro `\rlh`. No number changed because of the names. `report/data/far_goals.json` keeps the keys "residual alone" and "residual + length loss". The file `figures/success.pdf` keeps the page width that it had before the new names (474.64 pt), and a comment in `report/scripts/make_figures.py` gives the reason.

### About 22:16 to 22:45

- **Reacher cells of the two models with the length loss.** The report said that RLH-JEPA "was not run in Reacher" (caption of Figure 8, caption and two cells of Table 1, Section 6.2). This statement was false. The result files of 6 December exist in the copy of the Cloud Bursting results: `reacher_l2o_fact_uni_resid_fd2/reacher_l2_seg_o100/p{42,43,44}/metrics.yaml` (RLH-JEPA, 100.0 / 100.0 / 100.0, 50 of 50 tasks each) and `reacher_l2o_rand_uni_fd2/reacher_l2_seg_o100/p{42,43,44}/metrics.yaml` (length loss alone, 100.0 / 100.0 / 100.0). They come from the same batch as the Reacher cells of plain and RH-JEPA (`jobs/06_results/bursting/reacher/b_sweep.sbatch`, `b_diag.sbatch`, `reacher_chain.sh`). The training flags of the two models in that launcher are the flags of the other environments (`jobs/00_setup/launch_newenv.sh`, line 10). A helper agent that checked the numbers found the files, and the main session read them again.
  - Cause: `report/scripts/baselines_table.py` read this result folder for plain and RH-JEPA only.
  - Changes: the script reads the folder for RLH-JEPA as well. Figure 8 and Table 2 show 100.0 (100/100/100) for RLH-JEPA in Reacher. The two Reacher cells of Table 1 are 100, and its caption no longer says that these models were not run. Section 6.2 now says that the residual predictor raises the share of tasks solved in five of the six environments and that both models solve every task in Reacher. The caption of Figure 8 no longer says that RLH-JEPA was not run in Reacher.
  - The entry of 21:48 to 22:16 above that says "RLH-JEPA was not run in Reacher" is superseded by this entry.
- **Author's edits of Section 4 (received at about 22:22).** The author changed the second to fourth opening sentences ("baseline" in place of "remedy", "a complexity, extra training, or other disadvantage"), two sentences of the AWM paragraph, and the end of the Skill-JEPA paragraph ("This method is the lightest in terms of extra complexity compared to other baselines."). The author added a paragraph on ID-WM and, in a second message, the sentence "This method requires a decoder, which our method does not need." The agent corrected "vaailable" and "fails" and replaced "[insert reference]" with the citation of ID-WM.
- **Sentence removed by the author.** "Note that plain solved the task of the figure in a later run." left Section 3. The fact is kept in Appendix B, paragraph "Task of Figure 3" (`scripts/demo_video/RULE_failure_task.md`, Rule v3, item 4).
- **Check of Section 4 and of Related Work against the five papers.** A helper agent read the papers through a PDF question tool, which returns the most relevant pages only. No sentence was unsupported. Five sentences changed:
  - AWM: "and its authors hypothesize that the planner reaches states and actions that the model never saw in training" (the paper states this as a hypothesis, and its Section 4.4 weakens it).
  - Skill-JEPA: "attributes part of the failure to the action space" (the paper says "part of the difficulty").
  - GRASP: the gradient with respect to the state input "can be brittle".
  - GRASP: "At the step budget that its authors released for JEPA models (750 steps per planning call), one planning call in my evaluation takes 10 to 12 times as long". The 750 steps are in the released configuration (`config/eval/solver/grasp.yaml` of the authors' repository for JEPA models), and the pages of the paper that were read do not state them.
  - Related Work: Agrawal et al. "give two hypotheses for the failure of gradient planning" (it said "identify two failures").
- **Rounding.** The percentages of Section 7.1 are computed from unrounded shares. The rounded shares in the text give 88% where the text says 90%, and 42% where the text says 41%. One new sentence in Appendix B, "Seeds Behind Each Result", says so.
- **Appendix B, "Task of Figure 3".** The sentence on the 25 failed tasks now names its runs. Source: `scripts/demo_video/failure_scan_per_task.csv` (50 tasks, 25 failed by plain, a move through a wall in 3 of them and lost progress in 10 of them, neither in the 25 solved tasks). The 31 failed tasks of Section 3 are from another run of the same model (`jobs/04_problem/predicted_vs_real_progress.json`).
- **Other appendix repairs.** The caption of Table 2 no longer explains the mark (2), as no cell carries it. The Push-T table names its row "RH-JEPA (ours)". "The code flag" is now "the code flags" (two flags) in Section 2 and in Appendix B.
- **Typos repaired in the main text.** "about this). An added" to "about this.) An added"; "shows the plain and RH-JEPA" to "shows the plain predictor and RH-JEPA"; "are preserved 59%" to "are preserved at 59%".
- **Agent Log.** The author rewrote the opening and the subsection "Tooling and Division of Work" by hand at about 22:40. The agent repaired "an calling", "obvously" and the quotation marks. This part no longer holds these facts of the earlier form: that the author wrote no code by hand, that the author approved the large job submissions after about 300 jobs were queued at one time, that the author operated Cloud Bursting by hand, that the agent designed most of the individual tests, and that the author rewrote parts of the talk script.
- **Repository.** The repository was made public at 22:36 on the author's instruction, and the title block of the report says so. Before the change, the whole history was searched for keys, tokens, login codes and email strings inside files, and none was found.
- **Not verified.** "on the same type of GPU" in Section 4 (the GPU field of `report/data/planner_cost_dec22.json` is empty).
- **Still open.** Skill-JEPA has no result in Reacher (n.f. in Table 2), so the words "in the runs that have finished" stay.

### About 22:45 to 23:20

- **Skill-JEPA in Reacher.** The result reached Torch with the push of 23:12 EST. The three files `reacher_l2o_fixed2_skill_fd2/reacher_l2_seg_o100/p{42,43,44}/metrics.yaml` are from 21:49 and give 98.0 / 98.0 / 96.0 (49, 49 and 48 of 50 tasks), which is a mean of 97.3. Job 88482 ended as COMPLETED, and the status file of the push reports the proof line "skill prior start" in 3 of 3 seed logs. The same push holds GRASP with 150 steps in Reacher (96.0 / 96.0 / 98.0, a check row of Table 2).
- **Words removed with the author's approval (23:04).** "in the runs that have finished" left the abstract, contribution 5 and Section 8, and the clause on "n.f." left the caption of Figure 8, as no cell of the figure is unfinished. The caption of Table 2 keeps its clause, as some check rows still hold unfinished runs.
- **Agent Log.** Between 22:50 and 23:18 the author rewrote by hand the five failures and the paragraph on the consequence. The agent repaired typos in these pastes ("versionf", "the the", a missing "from", "that criteria", three verb or noun endings, a period and capitals in two headings, LaTeX quotation marks), and it listed for the author the facts that each new paragraph no longer holds.
- **Notes.** The old term "keep share" is now "kept share" in eight notes and job READMEs. The filed prediction `docs/baselines_prediction_dec22.md` and the files in `report/history` are unchanged, as they are dated records.
- **Two checks by helper agents (read-only).** One viewed every page of `report/main.pdf` and of `report/report_full.pdf` as images and found no layout defect in `main.pdf`. In `report_full.pdf`, the dots of single runs cover some value labels in the figure of the single-level models (page 19), and this is not corrected. The other compared both READMEs with the report and found no false number and no missing path.

### About 23:20 to 23:45

- **Agent Log.** The author rewrote by hand the paragraph "My Part." of the part on the author's own work (three paragraphs). The agent repaired typos in this paste (six spellings, one verb ending, one period in place of a comma, LaTeX quotation marks). At about 23:40 the author also rewrote the paragraph on how the results were verified, and the author replaced the list of six code parts with the paragraph "Special Manual Attention." The agent repaired the quotation marks and one "etc." there. The paragraph on the outputs that the author read is unchanged.

<!-- END-DEC22-EVENING -->
