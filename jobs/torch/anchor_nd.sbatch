#!/bin/bash
#SBATCH --account=torch_pr_236_cds
#SBATCH --partition=cs,cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
export HJEPA_HOME=/scratch/js16012/hjepa_home TMPDIR=/scratch/js16012/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
cd /scratch/js16012/H-JEPA_official/h_jepa; P=/scratch/js16012/envs/hjepa/bin/python
$P diag_anchor.py ant 2 l2o_rand_uni_nd_ts43 l2o_rand_uni_nd_ts44 l2o_rand_peak l2o_rand_peak_ts43 l2o_rand_peak_ts44 l2o_fact_fixed2_resid l2o_fact_fixed2_resid_ts43 l2o_fact_fixed2_resid_ts44 2>&1 | grep -v -i warn | tail -12 | cut -c1-300
$P diag_anchor.py fourroom 2 fourroom_l2o_rand_uni_nd_ts43 fourroom_l2o_rand_uni_nd_ts44 fourroom_l2o_rand_peak fourroom_l2o_rand_peak_ts43 fourroom_l2o_rand_peak_ts44 fourroom_l2o_fixed2_mI fourroom_l2o_fixed2_mEI 2>&1 | grep -v -i warn | tail -12 | cut -c1-300
$P diag_anchor.py cube 2 cube_l2o_rand_uni_nd 2>&1 | grep -v -i warn | tail -3 | cut -c1-300
echo "=== eval trajectory files"
$P - <<'PY'
import torch, glob
for f in ["assets/eval_trajs/ant/expert_grid_d3_n50.pt"] + glob.glob("assets/eval_trajs/*/*.pt")[:8]:
    try:
        d = torch.load(f, map_location="cpu", weights_only=False)
        def sh(x): return tuple(x.shape) if hasattr(x, "shape") else (f"{type(x).__name__}[{len(x)}]" if hasattr(x, "__len__") else type(x).__name__)
        print(f, type(d).__name__, {k: sh(v) for k, v in d.items()} if isinstance(d, dict) else sh(d))
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, (list, tuple)) and len(v): print("   ", k, "[0]:", {kk: sh(vv) for kk, vv in v[0].items()} if isinstance(v[0], dict) else sh(v[0]))
    except Exception as e: print(f, "ERR", repr(e)[:200])
PY
ls $HJEPA_HOME/*.h5 2>/dev/null | head; ls $HJEPA_HOME | head -30
