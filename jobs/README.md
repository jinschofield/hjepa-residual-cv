# Job scripts

The job scripts are grouped by the part of the report (`report/main.pdf`) that they serve.
The folder numbers follow an earlier numbering of the sections, and the following table gives the present sections.
Sections 1, 2 and 9 to 11 (introduction, background, related work, limitations and conclusion) need no runs of their own, and Section 4 uses the runs of Section 8.
The extended appendix and the long Agent Log are parts of the extended report (`report/report_full.pdf`).

| Folder | What it produces |
|---|---|
| `00_setup/` | Data download and conversion, environment checks, the code bundle for Cloud Bursting, and the check of the rendering bug in the Agent Log (Appendix A.2) |
| `04_problem/` | Section 3: the keep share of an off-data change (Figure 2), the share kept on real pairs, and the planning logs |
| `05_method/` | Sections 3 and 5: the extra move of a scaled latent action (Figure 5a) and the keep share at push 0.25 (Figure 5b). Section 7.2 and Appendix B.1: the open-loop error (Figure 9) |
| `06_results/` | Section 6: training and evaluation of plain and residual (Figure 6, and Table 1 in Appendix B), single-level models and far goals. Section 8: the four published remedies (`remedies/`, Figure 8, and Tables 2 and 3 in Appendix C.1) and other planners on Push-T (Appendix C.2). Extended appendix: the residual lower level and the comparison of compute |
| `07_mechanism/` | Section 7: the causal tests (Figure 7), CEM and the transplant test. Extended appendix: the values of CEM by training seed, the table of the transplant test, and the properties against success. Long Agent Log: the earlier tests |
| `08_learned_distance/` | Extended appendix: the exploitation gap, QRL and T2G heads, and the residual-only model with a learned distance |
| `archive/` | Scripts that serve no reported result (earlier ideas, tests of my DL project, smoke tests, slide drafts) |

Each folder has its own `README.md`.

Two scripts in `06_results/remedies/` read the finished runs of the published remedies.
- `check_cells.py` prints the counts of planner seeds and of saved tasks, the planner records, the difference between the saved config and the config of plain, and the log line of the active remedy. It prints no success value.
- `planner_cost.py` prints the time of one level-2 planning call for plain and for each remedy (Section 4), and it writes `report/data/planner_cost_dec22.json`.

## Which cluster runs each script?

- Scripts outside a `bursting/` folder ran on NYU Torch (research runs).
- Scripts under `06_results/bursting/` are kits for NYU Cloud Bursting (course runs). Each kit has a chain script that submits its jobs.

## What should I know before running a script?

- The scripts keep the absolute paths of my cluster. They read and write under `/scratch/js16012`.
- On the cluster, the Torch scripts ran from one working folder (`/scratch/js16012/tmp/bypass`), and the Bursting kits ran from their own unpacked folders. The scripts call each other through those folders, and they do not call each other through this repository. As a result, the move of the scripts into these groups changed no script.
- Set `HJEPA_HOME` and the Python path before use.

## Where are the filed predictions?

Each prediction was filed before its run, in a file named `<name>_prediction_<date>.md`.
The file sits in the folder of the result that it predicts.
`git ls-files 'jobs/*_prediction_*'` lists them all.
Most files also record the verdict below the prediction.
The prediction files are working records. They are kept as they were written.
