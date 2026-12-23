# The report of the CV project

This folder holds the report, its figures, the scripts that draw them and the small data files that they read.
Paths in this file are relative to this folder, unless stated otherwise.

## What are the files of the report?

- `main.pdf` is the submission, and `main.tex` is its source. Its main text is within the limit of 9 pages, and the references and three appendices follow it.
- `agent_log.tex` is Appendix A, the Agent Log. Appendix B (Experimental Set-up) and Appendix C (Baselines) are in `appendix.tex`. Appendix B holds Table 1 and, in Appendix B.1, Figure 9. Appendix C holds the tables of the baselines.
- `report_full.pdf` is the extended report, and it is not the submission. It holds the same main text, the long form of the Agent Log (`agent_log_full.tex`) and the extended appendix (`appendix_full.tex`). The main text of `main.pdf` cites this appendix as "the extended appendix".
- The file `graveyard.tex` is a table of abandoned ideas. It is kept in the repository, and it is not part of either report.
- `refs.bib` is `docs/references.bib` of the repository plus the entries added for this report.
- `CLAIM_AUDIT.md` traces each number of the report to its file (audit of 13 Dec). Its addendum of 18 Dec lists (1) the new numbers with their sources, (2) every move from the main text to an appendix, and (3) every cut. Its later addenda are dated, and the section, table and appendix numbers in each entry are those of the report at the date of the entry. The section "Dec 22 (evening)" lists the moves, the cuts and the layout changes of that evening.
- `scripts/style_diff_check.py` checks that a rewrite dropped no number, citation or label. Its last output is `style_diff_check.txt`.

## How do I build the report?

The following command writes `main.pdf`.

    /scratch/js16012/bin/tectonic -X compile main.tex

The file `full.tex` sets the switch `\fullreport` and reads `main.tex`.
With this switch, `main.tex` reads `agent_log_full.tex` and `appendix_full.tex` in place of `agent_log.tex` and `appendix.tex`.
The same command on `full.tex` writes `full.pdf`, which I store as `report_full.pdf`.

## Which script draws each figure?

I run the figure scripts from the repository root with `/scratch/js16012/envs/hjepa/bin/python`.
They read the result trees under `$HJEPA_HOME/results` and the small JSON files in `data/`, and they write the PDFs in `figures/`.

| Figure | File | Script | Inputs |
|---|---|---|---|
| 1 | `figures/schematic.pdf` | `scripts/make_figures_extra.py` | none (drawn) |
| 2 | `figures/keep_by_level.pdf` | `scripts/make_figure_keep_by_level.py` (`scripts/make_figures_extra.py` also runs it) | `data/keep_by_level.json`, a copy of the keep shares at push 0.1 from the outputs of `jobs/04_problem/collapse_dec10.py` of the repository. The dashed line reads `data/keep_on_real_pairs.json`, a copy of the shares kept on pairs of real segments from the outputs of `jobs/04_problem/forward_share_truth_dec10.py` (Push-T: `forward_share_truth_dec22_nz.py`) |
| 3 | `figures/failures.pdf` | `scripts/make_figures_extra.py` | two stills of the rendered video of AntMaze Task 35, which `scripts/demo_video/render_video.py` of the repository writes and which are not in the repository |
| 4 | `figures/trajectories.pdf` | `scripts/make_figures_extra.py` | two stills of the rendered videos of AntMaze Task 30, which are not in the repository |
| 5 | `figures/properties.pdf` | `scripts/make_figure_properties.py`, which `scripts/make_figures.py` also runs | `data/anchor_k_<env>.json`, `data/fws_corr_dec9.json` |
| 6 | `figures/success.pdf` | `scripts/make_figures.py` | Panel (a) uses values typed into the script with their source, and panel (b) reads the result trees |
| 7 | `figures/causal.pdf` | `scripts/make_figures.py` | the result trees |
| 8 | `figures/remedies.pdf` | `scripts/make_figure_remedies.py` | `data/baselines_dec22.json` |
| 9 | `figures/error_growth.pdf` | `scripts/make_figures_extra.py` | `data/compose2.json` |

Figures 1 to 8 are in the main text, and Figure 9 is in Appendix B.1.
Figure 8 has eight panels. Six panels show the standard goals, and two panels show the far goals (FourRoom at three doors and AntMaze at five cells).

The extended appendix has two further figures, and `scripts/make_figures.py` draws both.
- `figures/correlations.pdf` reads `data/fws_corr_dec9.json`.
- `figures/single_level.pdf` reads `data/lower_level_dec9.json`. `scripts/make_figure_single_level.py` draws this figure alone.

The files `figures/demo_strip.pdf` and `figures/overshoot_curves.pdf` belong to earlier versions of the report, and neither report includes them.

`scripts/make_figures.py` also writes the values that it used: `data/far_goals.json`, `data/causal.json` and, through `scripts/make_figure_properties.py`, `data/properties.json`.

## What are the other data files?

- `data/lower_level_dec9.json` holds the single-level results from the Bursting run logs of 9 Dec. Those logs are not on Torch. The Reacher values of the ordinary model were added on 18 Dec from the result files copied to `/scratch/js16012/burst_results`.
- `scripts/coverage_cells.py` computes the cells of the QRL heads trained on reduced data, with their paired bootstrap intervals, from the result files. Its output is `data/coverage_cells.txt`.
- `data/cem2_table_dec18.txt` is the output of the CEM table script (`jobs/07_mechanism/cem2_table.py` of the repository) on 18 Dec.
- `scripts/baselines_table.py` reads the result files of the four published remedies at planner seeds 42, 43 and 44. At standard goals, it reads a result from NYU Torch first and from the copy of the Cloud Bursting results second. At far goals, it reads NYU Torch only. It writes `data/baselines_dec22.json`. With `--tex`, it also writes the rows of Table 2 (`tables/remedies_rows_full.tex`), the rows of Table 3 (`tables/remedies_far_rows.tex`) and a short form of the rows of Table 2 without the single planner seeds (`tables/remedies_rows.tex`), and it replaces the rows of Table 2 and of Table 3 between their marker lines in `appendix.tex`.
- `scripts/make_figure_remedies.py` draws Figure 8 from `data/baselines_dec22.json`, and it holds no result value.
- `data/planner_cost_dec22.json` is the output of `jobs/06_results/remedies/planner_cost.py` of the repository, which prints the time of one level-2 planning call for plain and for each remedy (Section 4).

The README at the repository root maps each result of the report to its code and its job scripts.
