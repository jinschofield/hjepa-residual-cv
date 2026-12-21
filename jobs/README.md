# Job scripts

The job scripts are grouped by the section of the report (`report/main.pdf`) that they serve.
The number of a folder is the number of that section.
Sections 1 to 3 (introduction, related work and background) need no runs of their own.

| Folder | What it produces |
|---|---|
| `00_setup/` | Data download and conversion, environment checks, the code bundle for Cloud Bursting, and the check of the rendering bug in the Agent Log (Appendix A.2) |
| `04_problem/` | Section 4: the keep share of an off-data change, the share kept on real pairs, and the planning logs |
| `05_method/` | Section 5: the extra move of a scaled latent action (Figures 3a and 8), the keep share at push 0.25 (Figure 3b), and the open-loop error (Appendix F, Figure 9) |
| `06_results/` | Section 6: training and evaluation of plain and residual (Figure 4), single-level models, far goals, the residual lower level, compute, and other planners on Push-T |
| `07_mechanism/` | Section 7: the causal tests (Figure 5), CEM (Table 9), the transplant test (Appendix D), properties against success (Figure 6), and the earlier tests of Appendices A and B |
| `08_learned_distance/` | Section 8 and Appendix H: the exploitation gap, QRL and T2G heads, and the residual-only model with a learned distance |
| `archive/` | Scripts that serve no reported result (earlier ideas, tests of my DL project, smoke tests, slide drafts) |

Each folder has its own `README.md`.

## Which cluster runs each script?

- Scripts outside a `bursting/` folder ran on NYU Torch (research runs).
- Scripts under `06_results/bursting/` are kits for NYU Cloud Bursting (course runs). Each kit has a chain script that submits its jobs.

## What should I know before running a script?

- The scripts keep the absolute paths of my cluster. They read and write under `/scratch/js16012`.
- On the cluster, the Torch scripts ran from one working folder (`/scratch/js16012/tmp/bypass`), and the Bursting kits ran from their own unpacked folders. The scripts call each other through those folders, not through this repository. Thus moving them into groups here changed no script.
- Set `HJEPA_HOME` and the Python path before use.

## Where are the filed predictions?

Each prediction was filed before its run, in a file named `<name>_prediction_<date>.md`.
The file sits in the folder of the result that it predicts.
`git ls-files 'jobs/*_prediction_*'` lists them all.
Most files also record the verdict below the prediction.
The prediction files are working records. They are kept as they were written.
