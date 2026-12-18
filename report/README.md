# CV final report

- `main.tex` is the report. `agent_log.tex` (Agent Log) and `graveyard.tex` (Graveyard of Ideas) are its first two appendices. `refs.bib` is `docs/references.bib` plus the entries added for this report.
- Build: `/scratch/js16012/bin/tectonic -X compile main.tex` (writes `main.pdf`). The main text ends on page 9, and the references start on page 10.
- Figures: `/scratch/js16012/envs/hjepa/bin/python report/scripts/make_figures.py` from the repository root. The script reads the result trees under `$HJEPA_HOME/results` and the small JSON files in `data/`, and writes the PDFs in `figures/` plus the values it used (`data/far_goals.json`, `data/causal.json`, `data/properties.json`). `make_figures_extra.py` draws the schematic, the demo strip, the overshoot curves and the open-loop error figure. `make_figure_single_level.py` redraws only `figures/single_level.pdf` from `data/lower_level_dec9.json`.
- `data/lower_level_dec9.json` holds the single-level results from the Bursting run logs of 9 Dec. Those logs are not on Torch. The Reacher values of the ordinary model were added on 18 Dec from the result files copied to `/scratch/js16012/burst_results`.
- `scripts/coverage_cells.py` computes the reduced-data QRL cells and their paired bootstrap intervals from the result files. Its output is `data/coverage_cells.txt`. `data/cem2_table_dec18.txt` is the output of the CEM table script on 18 Dec.
- `CLAIM_AUDIT.md` traces each number of the report to its file (audit of 13 Dec). Its addendum of 18 Dec lists the new numbers with their sources, every move from the main text to an appendix, and every cut.
- `scripts/style_diff_check.py` checks that a rewrite dropped no number, citation or label. Its last output is `style_diff_check.txt`.
- Red `[TODO: ...]` marks text that the team still owes: authors and NetIDs, individual contributions, grader access, and two items in the Agent Log.
