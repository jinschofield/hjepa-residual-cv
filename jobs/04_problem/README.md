# Section 3: the problem

These scripts measure how the plain top level erases an off-data change of the state.
Sections 5.1 and 5.2 reuse the same measures for the residual model.
They ran on NYU Torch.

| Result | Scripts |
|---|---|
| Keep share of an off-data change, levels 1 to 3 (Sections 3 and 5.1, Figure 2) | `collapse_dec10.py`, run by `collapse_dec10.sbatch`. The table and verdict come from `collapse_dec10_table.py`, which reads `collapse_dec10_<env>_{l1,up}.json`. The prediction filed before the runs is `collapse_prediction_dec10.md`. |
| Share kept on pairs of real segments (Sections 3 and 5.1, and the dashed line of Figure 2) | `forward_share_truth_dec10.py`, run by `fshare.sbatch`. Its outputs are `forward_share_truth_dec10_<env>.json`, and its prediction is `forward_share_truth_prediction_dec10.md`. In Push-T, 74 to 92 of about 12,000 pairs have two equal start states, so the median of this script is undefined there. `forward_share_truth_dec22_nz.py` (run by `fshare_nz.sbatch` on 22 Dec) is a copy that leaves these pairs out and counts them. Its outputs `forward_share_truth_dec22_nz_<env>.json` equal the first outputs in AntMaze, FourRoom and Cube, and the figure uses its Push-T value. |
| Planning logs: reversed plans, subgoals reached, and distance of the chosen latent actions from the data (Sections 3, 5.1 and 5.2, with further measures in the extended appendix) | `hijack/` and `hijack_prediction_dec9.md` (see below) |

## What is in `hijack/`?

- `hijack_run.py` adds a read-only hook on the top-level search. It logs the chosen latent actions, the stored set and the imagined cost of other choices. `hijack.sbatch` and `hijack_both.sbatch` run it, one process per AntMaze task.
- `hijack_analyze.py`, `forget_analyze.py` and `pooled_charts.py` compute the reversed plans and the distance from the data. `final.sbatch` and `analyze.sbatch` run them.
- `paired.py` compares the two models task by task.
- `reach_q.py` (run by `reach_q.sbatch`) computes the share of subgoals reached.
- `tables/` holds the outputs, for example `pooled_table_full.md`, `paired_full.md` and `reach_q_full.json`. The comments in `report/main.tex` cite these three files at their path on the cluster.
