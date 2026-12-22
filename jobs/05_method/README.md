# Section 5: what the residual predictor changes

These scripts measure the two properties of the top level in Figure 5, and the open-loop error of Appendix E.
They ran on NYU Torch.

| Result | Scripts |
|---|---|
| Extra move of a scaled latent action (Figures 5a and 10) | `anchor_k.sbatch` and `anchor_k_arms.sbatch` run `h_jepa/diag_anchor_k.py`. `mk_anchor_k.py` wrote that diagnostic from `h_jepa/diag_anchor.py`. The outputs are copied to `report/data/anchor_k_<env>.json`. |
| Keep share at push 0.25 (Figure 5b) | `why.sbatch` runs `h_jepa/diag_why.py`. The table is `why_table_dec6.py`, and the filed prediction is `why_prediction_dec6.md`. |
| Open-loop error of the top level (Appendix E, Figure 11) | `compose2.sbatch` runs `h_jepa/diag_compose2.py`. The output is copied to `report/data/compose2.json`. |

The keep share at push 0.1 and the planning logs of Sections 5.1 and 5.2 are in `../04_problem/`.
