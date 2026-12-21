# Environment

- Python 3.11.13, PyTorch 2.7.1 (CUDA 12.8), Lightning 2.6, Hydra 1.3, MuJoCo 3.14, OGBench 1.2.1 and gymnasium 1.2.3.
- `requirements.txt` is the full pinned list. It is a `pip freeze` of the environment that ran the Torch jobs (`/scratch/js16012/envs/hjepa`).
- Install: `python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && pip install -e .`
- The Reacher kit for Cloud Bursting has its own list: `jobs/06_results/bursting/reacher/requirements_burst.txt`.
- Training needs a GPU. Planning also runs on CPU nodes. On CPU nodes, Push-T and the MuJoCo environments render through a software OpenGL shim, whose path is in the job scripts.
- Data: the datasets and task files of the H-JEPA authors (see `docs/HJEPA_upstream.md`). Set `HJEPA_HOME` to the data and checkpoint folder.
