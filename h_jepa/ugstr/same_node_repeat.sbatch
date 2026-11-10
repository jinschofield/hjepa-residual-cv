#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=h200_cds,h200_public,a100_cds,l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# UG-STR noise-floor test: the same 6-task evaluation twice in ONE job on ONE GPU (same device, same kernels).  ENV=ant|pusht
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 MUJOCO_EGL_DEVICE_ID=${CUDA_VISIBLE_DEVICES%%,*}
export HJEPA_TRACE_STATE=1 HJEPA_SETTLE_SEED=1 HJEPA_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
H=/scratch/js16012/hjepa_home; cd /scratch/js16012/H-JEPA_official/h_jepa; echo "node $(hostname -s) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
if [ "$ENV" = ant ]; then ARM=l2o_rand_uni; CFG=ant_l2_seg; T=$H/ugstr/ant_train_snapshots_d3_n200.pt; else ARM=pusht_l2o_rand_uni; CFG=pusht_l2_seg; T=$H/ugstr/pusht_train_snapshots_240.pt; fi
for rep in 1 2; do OUT=$H/results/ugstr/$ENV/$ARM/determinism_samenode/rep$rep; rm -rf $OUT; mkdir -p $OUT
  /scratch/js16012/envs/hjepa/bin/python eval.py --config-name $CFG policy=$H/ckpts/$ENV/${ARM}_fd2/seed42/${ARM}_fd2_object.ckpt seed=42 output.dir=$OUT load_eval_trajs_path=$T eval.num_eval=6 eval.eval_budget=40 2>&1 | grep --line-buffered -v -i "warn\|deprecat" | tail -2
done
/scratch/js16012/envs/hjepa/bin/python - <<PY
import json,glob,numpy as np
key="trace_xy" if "$ENV"=="ant" else "trace_block_pose"
r1=sorted(glob.glob("$H/results/ugstr/$ENV/$ARM/determinism_samenode/rep1/chunks/*.json")); r2=sorted(glob.glob("$H/results/ugstr/$ENV/$ARM/determinism_samenode/rep2/chunks/*.json"))
for a,b in zip(r1,r2):
    A=np.asarray(json.load(open(a))[key]); B=np.asarray(json.load(open(b))[key]); d=np.abs(A-B).max(axis=(0,2)); first=int(np.argmax(d>1e-9)) if (d>1e-9).any() else -1
    print(f"SAMENODE $ENV {a.split('/')[-1]}: max diff {d.max():.3e}, first differing step {first}")
PY
