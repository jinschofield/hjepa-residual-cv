#!/usr/bin/env bash
# Builds a separate environment for LeWAM under /scratch (no existing env is touched).
# robomimic and DexMimicGen are left out: our environments do not need them.
set -euo pipefail
export UV_CACHE_DIR=/scratch/js16012/uv_cache
export UV_PYTHON_INSTALL_DIR=/scratch/js16012/uv_python
export TMPDIR=/scratch/js16012/tmp
export PYTHONNOUSERSITE=1
UV=/scratch/js16012/bin/uv
ENVDIR=/scratch/js16012/baselines/lewam_env
[ -d "$ENVDIR" ] || $UV venv "$ENVDIR" --python 3.11
$UV pip install --python "$ENVDIR/bin/python" torch torchvision --index-url https://download.pytorch.org/whl/cu128
# lewam's own dependency list (pyproject.toml at commit 85f014f), minus egl_probe: it is only a runtime import of
# robomimic (ToolHang), which our environments do not use, and it does not build here (no EGL headers for CMake).
$UV pip install --python "$ENVDIR/bin/python" \
    "stable-worldmodel[format,train]==0.1.1" "stable-pretraining==0.1.7" "timm>=1.0.20" pygame pymunk shapely \
    "ogbench==1.2.1" "mujoco==3.8.1" "dm_control==1.0.41" "robosuite==1.5.1" termcolor tensorboardX psutil
$UV pip install --python "$ENVDIR/bin/python" --no-deps -e /scratch/js16012/baselines/lewam
$UV pip list --python "$ENVDIR/bin/python" | grep -i -E "^(torch|torchvision|stable|mujoco|dm.control|ogbench|h5py|hdf5plugin|numpy|timm|hydra|lewam|robosuite) " 
echo INSTALL_DONE
