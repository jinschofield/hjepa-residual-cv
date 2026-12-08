#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: RoboCasa scoping build. A separate Python 3.11 environment (RoboCasa pins mujoco 3.3.1 and numpy 2.2.5; the H-JEPA environment has 3.14 and 2.4.6),
# the code, a light asset set, and a DRY RUN of the dataset download for four atomic tasks. Nothing large is downloaded except the light assets.
export TMPDIR=/scratch/js16012/tmp UV_CACHE_DIR=/scratch/js16012/uv_cache PIP_CACHE_DIR=/scratch/js16012/pip_cache HF_HOME=/scratch/js16012/hf_home PYTHONUNBUFFERED=1
R=/scratch/js16012/robocasa_home; V=/scratch/js16012/envs/rc; UV=/scratch/js16012/bin/uv; cd $R
echo "== internet"; timeout 20 curl -sI https://github.com | head -1 || { echo "NO_INTERNET on $(hostname -s)"; exit 7; }
echo "== venv"; [ -x $V/bin/python ] || $UV venv --python 3.11 $V 2>&1 | tail -2
echo "== code"; [ -d robosuite ] || git clone -q --depth 1 https://github.com/ARISE-Initiative/robosuite.git; [ -d robocasa ] || git clone -q --depth 1 https://github.com/robocasa/robocasa.git
git -C robocasa log -1 --format='robocasa %h %cd' --date=short; git -C robosuite log -1 --format='robosuite %h %cd' --date=short
echo "== install"; $UV pip install --python $V/bin/python -e ./robosuite 2>&1 | tail -2; $UV pip install --python $V/bin/python -e ./robocasa 2>&1 | tail -4
$V/bin/python -c "
import importlib.metadata as m
for p in ['mujoco','numpy','robosuite','robocasa','lerobot','torch','h5py','av','opencv-python','gymnasium']:
    try: print(p, m.version(p))
    except Exception as e: print(p,'-')"
echo "== asset script options"; $V/bin/python -m robocasa.scripts.download_kitchen_assets --help 2>&1 | tail -12
echo "== dataset dry run"; $V/bin/python -m robocasa.scripts.download_datasets --help 2>&1 | tail -16
yes n | $V/bin/python -m robocasa.scripts.download_datasets --split target --source human --tasks OpenDrawer TurnOnMicrowave CloseFridge PickPlaceCounterToStove --dryrun 2>&1 | tail -14
yes n | $V/bin/python -m robocasa.scripts.download_datasets --split pretrain --source mimicgen --tasks OpenDrawer TurnOnMicrowave CloseFridge PickPlaceCounterToStove --dryrun 2>&1 | tail -14
du -sh $V $R 2>/dev/null; echo "rc_setup done"
