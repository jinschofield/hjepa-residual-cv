# CV final report (draft)

- `main.tex` is the report and `agent_log.tex` its Agent Log appendix. `refs.bib` is `docs/references.bib` plus two entries.
- Build: `/scratch/js16012/bin/tectonic -X compile main.tex` (writes `main.pdf`).
- Figures: `/scratch/js16012/envs/hjepa/bin/python report/scripts/make_figures.py` from the repository root. The script reads the result trees under `$HJEPA_HOME/results` and the small JSON files in `data/`, and writes the PDFs in `figures/` plus the values it used (`data/far_goals.json`, `data/causal.json`, `data/properties.json`).
- `data/lower_level_dec9.json` holds the single-level results from the Bursting run logs of 9 Dec. Those logs are not on Torch.
- Red `[TODO: ...]` marks text still owed: authors, individual contributions, pending results.
