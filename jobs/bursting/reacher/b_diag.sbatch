#!/bin/bash
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --mem=22G
#SBATCH --time=06:00:00
#SBATCH --job-name=diag_reacher
#SBATCH --output=/scratch/js16012/H-JEPA_official/logs/%x_%j.out
# Dec 5: the problem measures for the four Reacher top levels, on a CPU node: far-action growth, waypoints at 25/50/100 steps, composition error.
source /scratch/js16012/burst_reacher/jobs/common.sh; export OMP_NUM_THREADS=24 CUDA_VISIBLE_DEVICES= TL_DEV=cpu; cd $R/h_jepa
A="reacher_l2o_fixed2 reacher_l2o_rand_uni reacher_l2o_fact_fixed2_resid reacher_l2o_fact_uni_resid"
f() { grep -v -i "warn\|deprecat" | grep -E "ERR|saved|skip|done|Error|line [0-9]+, in|^reacher/|growth|disp" | cut -c1-600; }
echo "== anchor"; $P diag_anchor_k.py reacher 2 $A 2>&1 | grep -v -i "warn\|deprecat" | tail -12 | cut -c1-400
echo "== waypoint 25 steps"; $P diag_waypoint.py reacher o25 $A 2>&1 | f
echo "== waypoint 50 steps"; WP_KD=2x5 $P diag_waypoint.py reacher o50 $A 2>&1 | f
echo "== waypoint 100 steps"; WP_KD=2x10 $P diag_waypoint.py reacher o100 $A 2>&1 | f
echo "== compose"; $P diag_compose2.py reacher $A 2>&1 | f
$P - <<'PY'
import json,os,glob
H=os.environ["HJEPA_HOME"]+"/results/diag/"
try:
    d=json.load(open(H+"anchor_k_reacher.json"))
    for k,v in d.items():
        if isinstance(v,dict) and "disp_k1_median" in v: print("DIAG growth",k,round(v["disp_k4_median"]/v["disp_k1_median"],2))
except Exception as e: print("DIAG anchor missing",e)
for t in ("o25","o50","o100"):
    try:
        for k,v in json.load(open(H+f"waypoint_reacher_{t}.json")).items():
            s=v["plan"]["search"]; print("DIAG waypoint",t,k,"W",round(s["w1_off_path"]["median"],2),"left",round(s["cost"]["median"],3))
    except Exception as e: print("DIAG waypoint missing",t,e)
try:
    for k,v in json.load(open(H+"compose2.json")).items():
        if k.startswith("reacher/"): print("DIAG compose",k,"open-loop",[round(x,2) for x in v["open_loop_rel"]])
except Exception as e: print("DIAG compose missing",e)
PY
echo "rc=0 diag done"
