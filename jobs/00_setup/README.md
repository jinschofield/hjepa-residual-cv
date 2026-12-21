# Setup: data, environments and rendering

These scripts prepare the data and check the environments. They produce no number of the report.
They ran on NYU Torch.

- `ogb_dl.sbatch`, `ogb_convert.sbatch` and `ogb_convert.py` download the OGBench image data and convert it to the H5 layout that the H-JEPA loader reads.
- `ogb_render_check*.py` and `ogb_render_check*.sbatch` check that the environments reproduce the recorded frames.
- `sc_checks.py`, `sc_cpu_test.sbatch` and `sc_smoke_gpu.sbatch` check the Scene evaluation environment.
- `reacher_*` download and prepare the Reacher data and check the Reacher environment, including its rendering on CPU nodes.
- `new_env_smoke.sbatch`, `newenv_cache.sbatch`, `cache_cpu.sbatch` and `launch_newenv.sh` make the level-1 latent caches of a new environment, on which the top level trains.
- `kit_prep.*`, `kit_test.sbatch`, `kit_eval.sbatch`, `kit_rebuild.sbatch` and `bundle_tar.sbatch` build and test the code bundle for Cloud Bursting.

## The rendering bug of Appendix A.2

On CPU nodes, a process that evaluates more than one chunk of AntMaze tasks renders the later chunks wrongly.
- `osmesa_chunk_fix_proposal.md` describes the cause.
- `osm_agree.py` is the check that the Agent Log cites.
