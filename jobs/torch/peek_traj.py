import torch, numpy as np, sys
R="/scratch/js16012/H-JEPA_official/h_jepa/assets/eval_trajs/"
for p in ["pusht/goal_offset_75_val.pt","ant/expert_grid_d3_n50.pt","ogbench/goal_offset_20_pickup_val.pt"]:
    d=torch.load(R+p,map_location="cpu",weights_only=False); print(p, [k for k in d.keys()], len(d["data"]))
    t=d["data"][0]; print("  ", {k:(tuple(np.asarray(v).shape), str(np.asarray(v).dtype), (float(np.asarray(v).min()), float(np.asarray(v).max())) if np.asarray(v).dtype.kind in 'fiub' and np.asarray(v).size else None) for k,v in t.items() if hasattr(v,'shape') or isinstance(v,(list,np.ndarray))})
