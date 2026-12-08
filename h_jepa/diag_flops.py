"""Nov 29: FLOPs of one top-level predictor call (H-JEPA) and of one denoiser call (our ID-WM-style generator), batch 1.  CPU."""
import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from torch.utils.flop_counter import FlopCounterMode
from reach.cfm import CondFlow
H = os.environ["HJEPA_HOME"]; out = {}
def flops(fn):
    with FlopCounterMode(display=False) as fc: fn()
    return fc.get_total_flops()
for env, arm, D in [("ant", "l2o_fixed2", 384), ("fourroom", "fourroom_l2o_fixed2", 192), ("pusht", "pusht_l2o_fixed2", 192), ("cube", "cube_l2o_fixed2", 192)]:
    m = torch.load(f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).eval(); j = m.get_level(2); d_max = int(j.seg_d_max)
    h = torch.randn(1, 1, j.predict.__self__.encoder.embed_dim if False else D); L = j.get_latent_action_queue().shape[-1] if j.get_latent_action_queue() is not None else 4
    try: h = torch.randn(1, 1, D); a = torch.randn(1, 1, L); f = flops(lambda: j.predict(h, j.action_embed(a).float() + j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()))
    except Exception as ex:
        print(env, "retry with other width", repr(ex)[:200]); D = 192 if D == 384 else 384; h = torch.randn(1, 1, D); f = flops(lambda: j.predict(h, j.action_embed(a).float() + j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()))
    pp = sum(p.numel() for n_, p in j.named_parameters() if "predictor" in n_ or "action_embed" in n_ or "dur_embed" in n_); pall = sum(p.numel() for p in j.parameters())
    g = CondFlow(D, 1, 1, 512, 4, n_delta=8).train(); x = torch.randn(1, 1, D); c = torch.randn(1, 1, D)
    fg = flops(lambda: g.velocity(x, torch.zeros(1), c, torch.full((1,), 5, dtype=torch.long)))
    out[env] = dict(D=D, action_dim=L, hjepa_pred_flops=f, hjepa_pred_params=pp, hjepa_level2_params=pall, gen_flops=fg, gen_params=sum(p.numel() for p in g.parameters()))
    print(env, json.dumps(out[env]), flush=True)
json.dump(out, open(f"{H}/results/diag/flops.json", "w"), indent=1)
