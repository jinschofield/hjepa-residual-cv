# Dec 8: shared environment for the OOD task-set jobs (CPU, software rendering). No model or checkpoint is loaded anywhere here.
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES= SDL_VIDEODRIVER=dummy MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa HJEPA_MUJOCO_GL=osmesa
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_LIBRARY_PATH=/scratch/js16012/tmp/osmesa_shim:/scratch/js16012/tmp/libgl_shim:$LD_LIBRARY_PATH
P=/scratch/js16012/envs/hjepa/bin/python; R=/scratch/js16012/H-JEPA_official/h_jepa; O=/scratch/js16012/hjepa_home/eval_trajs/ood_pieces; B=/scratch/js16012/tmp/ood_pieces
cd $R
