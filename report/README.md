# The report of the CV project

This folder holds the report, its figures, the scripts that draw them and the small data files that they read.
Paths in this file are relative to this folder, unless stated otherwise.

## What are the files of the report?

- `main.tex` is the report, and `main.pdf` is its build. The main text ends on page 9, and the references start on page 10.
- `agent_log.tex` is Appendix A, the Agent Log. Appendices B to I are in `appendix.tex`. The file `graveyard.tex` is a table of abandoned ideas. It is kept in the repository, and it is not part of the report.
- `refs.bib` is `docs/references.bib` of the repository plus the entries added for this report.
- `CLAIM_AUDIT.md` traces each number of the report to its file (audit of 13 Dec). Its addendum of 18 Dec lists (1) the new numbers with their sources, (2) every move from the main text to an appendix, and (3) every cut.
- `scripts/style_diff_check.py` checks that a rewrite dropped no number, citation or label. Its last output is `style_diff_check.txt`.

Note that red `[TODO: ...]` marks text that is still owed: authors and NetIDs, individual contributions, grader access, and two items in the Agent Log.

## How do I build the report?

The following command writes `main.pdf`.

    /scratch/js16012/bin/tectonic -X compile main.tex

## Which script draws each figure?

I run the figure scripts from the repository root with `/scratch/js16012/envs/hjepa/bin/python`.
They read the result trees under `$HJEPA_HOME/results` and the small JSON files in `data/`, and they write the PDFs in `figures/`.

| Figure | File | Script | Inputs |
|---|---|---|---|
| 1 | `figures/schematic.pdf` | `scripts/make_figures_extra.py` | none (drawn) |
| 4 | `figures/demo_strip.pdf` | `scripts/make_figures_extra.py` | the video `demo_task30.mp4`, which `scripts/demo_video/render_video.py` of the repository renders and which is not in the repository |
| 5 | `figures/properties.pdf` | `scripts/make_figures.py` | `data/anchor_k_<env>.json`, `data/fws_corr_dec9.json` |
| 6 | `figures/success.pdf` | `scripts/make_figures.py` | panel (a): values typed into the script with their source; panel (b): the result trees |
| 7 | `figures/causal.pdf` | `scripts/make_figures.py` | the result trees |
| 8 | `figures/correlations.pdf` | `scripts/make_figures.py` | `data/fws_corr_dec9.json` |
| 9 | `figures/single_level.pdf` | `scripts/make_figures.py`, or `scripts/make_figure_single_level.py` for this figure alone | `data/lower_level_dec9.json` |
| 10 | `figures/overshoot_curves.pdf` | `scripts/make_figures_extra.py` | `data/anchor_k_<env>.json` |
| 11 | `figures/error_growth.pdf` | `scripts/make_figures_extra.py` | `data/compose2.json` |

`scripts/make_figures.py` also writes the values that it used: `data/far_goals.json`, `data/causal.json` and `data/properties.json`.

## What are the other data files?

- `data/lower_level_dec9.json` holds the single-level results from the Bursting run logs of 9 Dec. Those logs are not on Torch. The Reacher values of the ordinary model were added on 18 Dec from the result files copied to `/scratch/js16012/burst_results`.
- `scripts/coverage_cells.py` computes the cells of the QRL heads trained on reduced data, with their paired bootstrap intervals, from the result files. Its output is `data/coverage_cells.txt`.
- `data/cem2_table_dec18.txt` is the output of the CEM table script (`jobs/07_mechanism/cem2_table.py` of the repository) on 18 Dec.

The README at the repository root maps each result of the report to its code and its job scripts.
