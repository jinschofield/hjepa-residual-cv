# Learned Distances: Further Results and Tables

This file extends Appendix H (Learned Distances: Results, Filed Predictions and Status) of the extended report (`report/report_full.pdf`, source `report/appendix_full.tex`).
The appendix letters in this file are those of the extended report.
It holds the results and the three tables that I moved out of that appendix on 22 Dec to shorten the report, under the headings that they had there.

## Exploitation Gap

Appendix H.2 (Exploitation Gap) defines the gap and gives the first two results of the list. The following two results complete the list.

- However, the search relies less on the learned distance with residual. Switching the cost from the latent distance to QRL raises optimism by $+0.86$ (AntMaze) and $+0.34$ (FourRoom) for plain, against $+0.28$ and $+0.13$ for residual. One step ahead, residual's imagined endpoints are half as optimistic in AntMaze (0.17 against 0.36).
- With QRL, plain and residual solve 76 and 80 in AntMaze, and 100 and 100 in FourRoom.

## Success with a Weaker Distance

Appendix H.3 (Success with a Weaker Distance) describes the test and gives two results of the list, which are that the premise fails and that residual alone + QRL at 10% is not shown to differ from plain + QRL. The following three results complete the list.

- The length loss with residual + QRL performs worse than plain + QRL at 10% ($-13.3$ [$-21.3$, $-4.7$] points).
- At 100% of the episodes, residual alone + QRL is also not shown to differ from plain + QRL, with $+0.7$ [$-6.7$, $+8.7$] points at standard goals and $-4.7$ [$-15.3$, $+6.7$] at five cells. These two cells are the AntMaze + QRL cells of the table "Learned Distances by Top Level" of Appendix H.3.
- From 100% to 10% of the episodes, residual + QRL falls from 83.3 to 76.7 at standard goals and from 64.0 to 54.7 at five cells, whereas plain + QRL moves from 82.7 to 82.7 and from 68.7 to 64.7. Note that no interval is computed for these falls.

For reference, plain + QRL solves 82.7% of AntMaze tasks and 68.7% at five cells (training seed 42), against 42.0% and 8.7% for plain alone.

Table: **QRL Heads Trained on Reduced Data.** The values denote tasks solved (%) in AntMaze at training seed 42, as the mean over planner seeds 42/43/44 (single runs in brackets). The difference is residual + QRL minus plain + QRL, with a paired bootstrap over the 50 tasks (10,000 resamples, 95% percentile interval). "not run" denotes that no evaluation exists and none is planned. The filed contrast is at least $+10$ points at 10% with an interval that excludes 0 (`t2g_both_prediction_dec13.md`, P3). Sources: `results/l2o_{fixed2,fact_fixed2_resid}_fd2/ant_l2_seg{,_d5}_dc_qrl_f{10,25}`; script `report/scripts/coverage_cells.py`, output `report/data/coverage_cells.txt`. The 100% rows of residual + QRL come from `jobs/08_learned_distance/bm16/resid_heads.md`.

| Goals | Share of episodes | plain + QRL | residual + QRL | Difference |
|---|---|---|---|---|
| Standard | 10% | 82.7 (84/74/90) | 76.7 (78/68/84) | $-6.0$ [$-14.7$, $+2.7$] |
| Standard | 25% | not run | not run | – |
| Standard | 100% | 82.7 (82/82/84) | 83.3 (86/80/84) | $+0.7$ [$-6.7$, $+8.7$] |
| Five cells | 10% | 64.7 (66/66/62) | 54.7 (46/58/60) | $-10.0$ [$-22.7$, $+2.7$] |
| Five cells | 25% | 65.3 (66/70/60) | 65.3 (80/58/58) | $0.0$ [$-10.0$, $+10.0$] |
| Five cells | 100% | 68.7 (66/72/68) | 64.0 (54/64/74) | $-4.7$ [$-15.3$, $+6.7$] |

## The Residual-Only Model with a Learned Distance

Appendix H.4 (The Residual-Only Model with a Learned Distance) gives the definitions, the filed rule and its verdict. The following item was filed together with E1.

- Also filed (E2). residual + head is above residual alone in FourRoom far and in both AntMaze settings, and within 5 points in Cube, Push-T and FourRoom at standard goals.

The following results complete the verdict of the filed rule.

- FourRoom far. We observe that the two heads give opposite results. With T2G, residual solves 93.3 against 39.3 for plain, and E1 is "above" as filed. With QRL, residual solves 18.0 against 45.3 for plain, and E1 is "below" ($-27.3$ [$-41.3$, $-12.7$]), whereas the filed prediction was "above" by about $+10$ with 50 to 70 solved. Thus this filed prediction is wrong in sign and in range. Note that the two heads also differ in mode, as QRL is added to the model cost and T2G replaces it, thus the contrast does not separate the kind of head from the mode.
- Cube. Both filed predictions of "above" are wrong, as neither E1 interval excludes 0. The tasks solved (52.0 and 52.0) lie in the filed ranges.
- AntMaze (standard goals and five cells), Push-T and FourRoom at standard goals with QRL. E1 is "no difference shown" in all seven finished cells, as filed, and every value of tasks solved lies in its filed range.
- E2. residual + head is above residual alone in both AntMaze settings with both heads ($+28.0$ to $+60.0$ points) and in FourRoom far with T2G ($+69.3$ [$+58.7$, $+79.3$]), as filed. In FourRoom far with QRL the filed "above" is wrong ($-6.0$ [$-20.0$, $+7.3$]). In Cube, Push-T and FourRoom at standard goals with QRL, E2 is within 5 points, as filed.

The residual + QRL cells with heads trained on reduced data belong to the test with QRL heads on reduced data of Appendix H.3 (Success with a Weaker Distance), and the table "QRL Heads Trained on Reduced Data" lists them.

Table: **E1 and E2 for the Residual-Only Cells.** E1 = (residual + head) $-$ (plain + head), and E2 = (residual + head) $-$ (residual, no head), in points, with the paired bootstrap 95% interval. $^{*}$ denotes an interval that excludes 0. Source: `jobs/08_learned_distance/bm16/resid_heads.md`.

| Setting | E1, QRL | E1, T2G | E2, QRL | E2, T2G |
|---|---|---|---|---|
| Cube | $+4.0$ [$-6.7$, $+14.7$] | $+7.3$ [$-4.0$, $+18.7$] | $-1.3$ [$-13.3$, $+10.0$] | $-1.3$ [$-12.0$, $+9.3$] |
| FourRoom far (3 doors) | $-27.3$ [$-41.3$, $-12.7$]$^{*}$ | $+54.0$ [$+39.3$, $+68.0$]$^{*}$ | $-6.0$ [$-20.0$, $+7.3$] | $+69.3$ [$+58.7$, $+79.3$]$^{*}$ |
| AntMaze, standard goals | $+0.7$ [$-6.7$, $+8.7$] | $+1.3$ [$-7.3$, $+10.0$] | $+32.0$ [$+21.3$, $+43.3$]$^{*}$ | $+28.0$ [$+15.3$, $+40.7$]$^{*}$ |
| AntMaze far (5 cells) | $-4.7$ [$-15.3$, $+6.7$] | $-3.3$ [$-16.0$, $+9.3$] | $+58.7$ [$+50.7$, $+66.7$]$^{*}$ | $+60.0$ [$+52.0$, $+68.0$]$^{*}$ |
| Push-T | $-6.7$ [$-16.0$, $+2.7$] | $-3.3$ [$-14.7$, $+7.3$] | $-4.0$ [$-13.3$, $+6.0$] | $0.0$ [$-8.7$, $+8.7$] |
| FourRoom, standard goals | $0.0$ [$0.0$, $0.0$] | pending | $+1.3$ [$0.0$, $+4.0$] | pending |

Table: **Filed Predictions and Outcomes for the Residual-Only Cells.** I filed the predictions on 17 Dec. The range is the predicted share of tasks solved (%). The second entry states whether residual + head is predicted to be above plain + head, with the filed probability. The outcome gives the tasks solved, the E1 verdict under the filed definition, and whether the filed prediction of E1 is correct. Source: `resid_heads_prediction_dec17.md`.

| Setting | Head | Filed prediction | Outcome |
|---|---|---|---|
| Cube | QRL | 52 to 60; yes, about $+6$ (55%) | 52.0; no difference shown; wrong |
| Cube | T2G | 52 to 60; yes, about $+10$ (60%) | 52.0; no difference shown; wrong |
| FourRoom far (3 doors) | QRL | 50 to 70; yes, about $+10$ (55%) | 18.0; below; wrong |
| FourRoom far (3 doors) | T2G | 60 to 95; yes, $+20$ or more (65%) | 93.3; above; correct |
| AntMaze, standard goals | QRL | 72 to 84; no difference shown (70%) | 83.3; no difference shown; correct |
| AntMaze, standard goals | T2G | 65 to 80; no difference shown (65%) | 79.3; no difference shown; correct |
| AntMaze far (5 cells) | QRL | 55 to 70; no difference shown or below (75%) | 64.0; no difference shown; correct |
| AntMaze far (5 cells) | T2G | 50 to 68; no difference shown or below (70%) | 65.3; no difference shown; correct |
| Push-T | QRL | 40 to 50; no difference shown (60%) | 41.3; no difference shown; correct |
| Push-T | T2G | 40 to 50; no difference shown (60%) | 45.3; no difference shown; correct |
| FourRoom, standard goals | QRL | 98 to 100; no difference shown (95%) | 100.0; no difference shown; correct |
| FourRoom, standard goals | T2G | 98 to 100; no difference shown (95%) | pending |
