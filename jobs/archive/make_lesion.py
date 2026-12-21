"""Lesion twins: the trained bypass model, held length 2, with the state-free path removed at inference (factored_mode = 'resid')."""
import os, shutil, sys, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa"); H = "/scratch/js16012/hjepa_home"
for env, arm in [("pusht", "pusht_l2o_fact_uni_lam0"), ("pusht", "pusht_l2o_fact_fixed2_lam0"), ("cube", "cube_l2o_fact_uni_lam0"), ("cube", "cube_l2o_fact_fixed2_lam0"), ("ant", "l2o_fact_uni_lam0"), ("ant", "l2o_fact_fixed2_lam0")]:
    src = f"{H}/ckpts/{env}/{arm}_fd2/seed42"; new = f"{arm}_nodelta_fd2"; dst = f"{H}/ckpts/{env}/{new}/seed42"; os.makedirs(dst, exist_ok=True)
    m = torch.load(f"{src}/{arm}_fd2_object.ckpt", map_location="cpu", weights_only=False); j = m.get_level(2); assert j.factored, arm
    j.factored_mode = "resid"; torch.save(m, f"{dst}/{new}_object.ckpt")
    for f in ("config.yaml", "normalizer.pt", "DONE"):
        if os.path.exists(f"{src}/{f}"): shutil.copy(f"{src}/{f}", f"{dst}/{f}")
    print("made", env, new, "force_dur", getattr(j, "force_dur", None), flush=True)
