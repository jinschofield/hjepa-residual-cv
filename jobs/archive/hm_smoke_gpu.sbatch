#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Nov 30: HumanoidMaze smoke test (rendering needs a GPU node): expert loads, 2 environments, 64x64, 4 episodes of 200 steps, stitch and explore;
# reports the time per step and whether the humanoid stays upright.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
cd /scratch/js16012/H-JEPA_official/scripts/data; rm -rf /scratch/js16012/tmp/bypass/hm_smoke
for t in stitch explore; do SECONDS=0
  /scratch/js16012/envs/hjepa/bin/python collect_humanoidmaze.py --config-name hm_smoke_$t hydra.run.dir=/scratch/js16012/tmp/bypass/hm_smoke/hydra_$t 2>&1 | grep -v -i "warn\|deprecat" | tail -6 | cut -c1-400
  f=/scratch/js16012/tmp/bypass/hm_smoke/hm_smoke_$t.h5
  if [ -f $f ]; then echo "SMOKE_OK $t in ${SECONDS}s"; /scratch/js16012/envs/hjepa/bin/python - $f <<'P'
import h5py,sys,numpy as np
f=h5py.File(sys.argv[1]); print({k:(f[k].shape,str(f[k].dtype)) for k in f.keys()})
for k in f.keys():
    if k in ('qpos','state','proprio','xy','observation'):
        x=f[k][:]; print(k,'first row',np.round(x[0][:8],2),'| col2 (height if qpos) min %.2f mean %.2f'%(x[:,2].min(),x[:,2].mean()) if x.ndim==2 and x.shape[1]>2 else '')
if 'xy' in f and 'ep_len' in f and 'ep_offset' in f:
    for o,l in zip(f['ep_offset'][:],f['ep_len'][:]): xy=f['xy'][o:o+l]; print('episode: net xy move %.2f, path %.2f'%(np.linalg.norm(xy[-1]-xy[0]),np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()))
P
  else echo "SMOKE_FAIL $t"; fi
done
