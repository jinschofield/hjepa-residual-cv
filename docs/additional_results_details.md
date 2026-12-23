# Additional Results: Values and Pending Experiments Moved out of Appendix C

This file extends Appendix C (Additional Results, Tables and Figures) of the extended report (`report/report_full.pdf`, source `report/appendix_full.tex`).
The appendix letters in this file are those of the extended report, and the section numbers are those of the main text.
It holds the values and the list of pending experiments that I moved out of that appendix on 22 Dec to shorten the report, under the headings that they had there.

## Residual Lower Level

The list of Appendix C under this heading began with the following item. The table "Lower Level × Top Level" of Appendix C shows its values.

- In AntMaze and FourRoom, the best cell is the same with either lower level (residual + length loss). With the plain and the residual lower level, it solves 69.8 and 64.0 in AntMaze, and 100 and 99.8 in FourRoom.

## CEM Results by Training Seed

The list of Appendix C under this heading began with the following item. The table "Gradient Descent (GD) Against CEM at the Top Level" of Appendix C shows its values.

- Training seed 43 agrees with training seed 42, as plain solves 22 and residual 78 under CEM (+56), against +22 under gradient descent (76 to 98, planner seed 42). The ratio is 2.5.

The caption of the same table held the following two notes on the ratios of single training seeds. The main text no longer states these two ratios, and `docs/details_omitted_from_main_text.md` lists them under the heading "Mechanism: Why the Residual Predictor Helps".

The $r$ of 1.53 in Section 7.2 (Gradient-Free Planning with CEM) divides the seed-42 CEM gain ($+50$) by the three-seed GD gain. The seed-43 ratio of 2.5 in Section 7.2 (Gradient-Free Planning with CEM) uses the standard evaluation run of plain (76); with the filed reference run (72) the GD gain is $+26$ and the ratio is 2.15.

## Pending Experiments

One residual-only cell with a learned distance is pending: residual + T2G in FourRoom at standard goals, planner seeds 43 and 44 (Appendix H, "Learned Distances: Results, Filed Predictions and Status").
I have neither run nor queued the following: (1) CEM in Push-T and Cube and the rest of FourRoom seed 44 (Section 7.2, "Gradient-Free Planning with CEM"), (2) the two properties in the single-level models (Section 6.3, "Single-Level World Models"), and (3) training seeds 43 and 44 for the Push-T and Cube cells of the table "Lower Level × Top Level" of Appendix C.
