"""Dec 10: per-call FLOPs (forward, and forward+backward w.r.t. the action conditioning) of the level-1 and level-2 predictors of the
Push-T residual H-JEPA (pusht_l2o_fact_fixed2_resid_fd2), batch 1, context 1 and 3 tokens (history_size 3).  CPU, torch FlopCounterMode."""
import os, sys, json, torch
sys.path.insert(0, "/scratch/js16012/H-JEPA_official/h_jepa")
from torch.utils.flop_counter import FlopCounterMode
H = os.environ["HJEPA_HOME"]; arm = "pusht_l2o_fact_fixed2_resid_fd2"
m = torch.load(f"{H}/ckpts/pusht/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).eval()
def fl(fn):
    with FlopCounterMode(display=False) as fc: fn()
    return fc.get_total_flops()
def in_dim(mod):
    for x in mod.modules():
        if isinstance(x, torch.nn.Linear): return x.in_features
        if isinstance(x, torch.nn.Conv1d): return x.in_channels
out = {}
for lev in (1, 2):
    j = m.get_level(lev); D = 192
    pp = sum(p.numel() for p in j.predictor.parameters()); pall = sum(p.numel() for p in j.parameters())
    r = dict(predictor_params=pp, level_params_total=pall)
    for T in (1, 3):
        h = torch.randn(1, T, D)
        if lev == 2:
            dmax = int(j.seg_d_max); a = torch.randn(1, T, 4)
            cfn = lambda a: j.action_embed(a).float() + j.dur_embed(torch.full((1, T, 1), 2 / dmax)).float()
        else:
            a = torch.randn(1, T, in_dim(j.action_embed)); cfn = lambda a: j.action_embed(a).float()
        r[f"fwd_flops_T{T}"] = fl(lambda: j.predict(h, cfn(a)))
        a2 = a.clone().requires_grad_(True)
        r[f"fwdbwd_flops_T{T}"] = fl(lambda: j.predict(h, cfn(a2))[:, -1].pow(2).sum().backward())
    out[f"level{lev}"] = r; print(lev, json.dumps(r), flush=True)
json.dump(out, open("/scratch/js16012/hjepa_talks/cv_thu/compute/flops_pusht_resid.json", "w"), indent=1)
