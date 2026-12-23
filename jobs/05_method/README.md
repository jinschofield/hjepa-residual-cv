# Section 5: what the residual predictor changes

These scripts measure the two properties of the top level in Figure 5, and the open-loop error of Section 7.2, which Figure 9 in Appendix B.1 shows.
They ran on NYU Torch.

| Result | Scripts |
|---|---|
| Extra move of a scaled latent action (Figure 5a) | `anchor_k.sbatch` and `anchor_k_arms.sbatch` run `h_jepa/diag_anchor_k.py`. `mk_anchor_k.py` wrote that diagnostic from `h_jepa/diag_anchor.py`. The outputs are copied to `report/data/anchor_k_<env>.json`. |
| Keep share at push 0.25 (Figure 5b) | `why.sbatch` runs `h_jepa/diag_why.py`. The table is `why_table_dec6.py`, and the filed prediction is `why_prediction_dec6.md`. |
| Open-loop error of the top level (Section 7.2, and Figure 9 in Appendix B.1) | `compose2.sbatch` runs `h_jepa/diag_compose2.py`. The output is copied to `report/data/compose2.json`. |

The keep share at push 0.1 and the planning logs of Sections 5.1 and 5.2 are in `../04_problem/`.
