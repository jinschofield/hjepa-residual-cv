#!/usr/bin/env python3
"""Dec 17: residual-only model with learned distances -> resid_heads.md (run: python3 rh_table.py)."""
from paired import *
CELLS = [("Cube", "cube_", "cube_l2_seg", "cube_l2_seg", T, ""), ("FourRoom far (3 doors)", "fourroom_", "far_c3", "cpu_c3", B, ""),
         ("AntMaze normal", "", "ant_l2_seg", "ant_l2_seg", B, "_f100"), ("AntMaze far 5 cells", "", "ant_l2_seg_d5", "ant_l2_seg_d5", B, "_f100"),
         ("Push-T", "pusht_", "pusht_l2_seg", "pusht_l2_seg", T, ""), ("FourRoom normal", "fourroom_", "fourroom_l2_seg", "fourroom_l2_seg", B, "")]
o = ["# Residual-only model with learned distances (Dec 17-18 2026)", "", "Pre-registration: /scratch/js16012/tmp/bypass/resid_heads_prediction_dec17.md. Training seed 42, 50 tasks, success %, mean (planner 42/43/44). QRL is added to the model cost (weight 1, power 2); T2G replaces it (power 1). Paired bootstrap over tasks (10,000 resamples): difference in points with a 95% interval; * = interval excludes 0. T = /scratch/js16012/hjepa_home/results/, B = /scratch/js16012/burst_results/.", ""]
for name, pre, tb, nh, qroot, suf in CELLS:
    R, Pl, Bo = f"{pre}l2o_fact_fixed2_resid_fd2", f"{pre}l2o_fixed2_fd2", f"{pre}l2o_fact_uni_resid_fd2"
    C = {"residual, no head": T + f"{R}/{nh}", "residual + QRL": T + f"{R}/{tb}_dc_qrl{suf}", "residual + T2G": T + f"{R}/{tb}_dc_t2g",
         "plain, no head": T + f"{Pl}/{nh}", "plain + QRL": qroot + f"{Pl}/{tb}_dc_qrl", "plain + T2G": T + f"{Pl}/{tb}_dc_t2g",
         "both, no head": T + f"{Bo}/{nh}", "both + QRL": T + f"{Bo}/{tb}_dc_qrl", "both + T2G": T + f"{Bo}/{tb}_dc_t2g"}
    L = {k: load(v) for k, v in C.items()}
    o += [f"## {name}", "", "| row | mean (planner 42/43/44) | path |", "|---|---|---|"] + [f"| {k} | {fmt(L[k])} | `{C[k].replace(T, 'T/').replace(B, 'B/')}` |" for k in C]
    o += ["", "| paired comparison | difference |", "|---|---|"]
    for h in ("QRL", "T2G"):
        o += [f"| E1: (residual + {h}) - (plain + {h}) | {paired(L['residual + ' + h], L['plain + ' + h])} |", f"| E2: (residual + {h}) - (residual, no head) | {paired(L['residual + ' + h], L['residual, no head'])} |",
              f"| (both + {h}) - (residual + {h}) | {paired(L['both + ' + h], L['residual + ' + h])} |"]
    o.append("")
open("/scratch/js16012/tmp/bypass/bm16/resid_heads.md", "w").write("\n".join(o) + "\n"); print("\n".join(o))
