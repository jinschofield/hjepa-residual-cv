"""FLOPs of the lifted level 3 against the old-chunking level 3 (2026-11-09, user request): (a) one training step (forward + backward of the
level-3 predictor and macro-action encoder on a batch of 128 windows, history 3) and (b) one planning call (predictor forward+backward over
num_samples x horizon candidates, as the GD planner does per iteration).  Uses torch.utils.flop_counter on the real models and caches."""
import sys, os, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.flop_counter import FlopCounterMode
from train_l3 import Cache
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = "cuda"
ARMS = {}   # label: (run, cache, held, level) -- every arm of the lengths-past-three comparison (Nov 12); missing checkpoints are skipped
for env, p, l1c, dense, std in (("ant", "", "l1_val.pt", "dense_l2uni_val.pt", "l2uni_std_val.pt"), ("pusht", "pusht_", "pusht_l1_val.pt", "dense_pusht_l2uni_val.pt", None), ("cube", "cube_", "cube_l1_val.pt", "dense_cube_l2uni_val.pt", None), ("fourroom", "fourroom_", "fourroom_l1_val.pt", "dense_fourroom_l2uni_val.pt", None)):
    for lab, run, held in (("level 2 fixed 2", f"{p}l2o_fixed2", 2), ("level 2 uniform 1-3", f"{p}l2o_rand_uni", 2), ("level 2 sparse fixed 4", f"{p}l2o_sp_fixed4_wh", 4), ("level 2 sparse uniform 1-7", f"{p}l2o_sp_uni7_wh", 4), ("level 2 sparse density 1-7", f"{p}l2o_sp_hd3_wh", 4)):
        ARMS[f"{env}: {lab} ({run})"] = (f"{env}/{run}", f"{H}/l3cache/{l1c}", held, 2)
    for lab, run, held in (("lifted fixed 4", f"{p}l3d_fixed4_wh", 4), ("lifted uniform 1-7", f"{p}l3d_uni7_wh", 4), ("lifted density 1-7", f"{p}l3d_hd3_wh", 4), ("lifted fixed 2", f"{p}l3d_fixed2_wh", 2), ("lifted uniform 1-3", f"{p}l3d_uni3_wh", 2)):
        ARMS[f"{env}: {lab} ({run})"] = (f"{env}/{run}", f"{H}/l3cache/{dense}", held, 3)
    if std:
        ARMS[f"{env}: old chunking fixed 2 on our level 2 (l3s_fixed2_wh)"] = (f"{env}/l3s_fixed2_wh", f"{H}/l3cache/{std}", 2, 3); ARMS[f"{env}: old chunking uniform 1-3 on our level 2 (l3s_rand_uni_wh)"] = (f"{env}/l3s_rand_uni_wh", f"{H}/l3cache/{std}", 2, 3)
        ARMS[f"{env}: old chunking uniform 1-3 on authors' level 2 (l3_rand_uni)"] = (f"{env}/l3_rand_uni", f"{H}/l3cache/val.pt", 2, 3); ARMS[f"{env}: old chunking fixed 2 on authors' level 2 (l3_fixed2)"] = (f"{env}/l3_fixed2", f"{H}/l3cache/val.pt", 2, 3)
def count(fn):
    fc = FlopCounterMode(display=False)
    with fc: fn()
    return fc.get_total_flops()
for label, (run, cache_path, held, level) in ARMS.items():
    name = run.split("/")[1]; ck = f"{H}/ckpts/{run}/seed42/{name}_object.ckpt"
    if not (os.path.exists(ck) and os.path.exists(cache_path)): print(f"{label}: skipped (missing checkpoint or cache)", flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).to(dev); jepa = m.get_level(level)
    if not hasattr(jepa, "action_encoder") or not hasattr(jepa.action_encoder, "pos"): print(f"{label}: skipped (not a segmented level)", flush=True); continue
    d_max = jepa.action_encoder.pos.shape[0] - 1                                     # the model's own max chunk (fixed 4 -> 4, uniform 1-7 -> 7, old chunking 2 / 3)
    cache = Cache(cache_path, dev); B, hist = 128, 3; L = hist * d_max + 1
    starts = torch.as_tensor(np.random.default_rng(0).choice([cache.off[e] for e in cache.eps if cache.T2[e] > L + 1], size=B), device=dev)
    emb, act = cache.span(starts, L); seg = torch.full((B, hist), held, device=dev, dtype=torch.long)
    jepa.train()
    def train_step():
        h, c, _ = segment_states_and_actions(jepa, emb, act, seg, d_max); pred = jepa.predict(h[:, :hist], c[:, :hist]); loss = ((pred - h[:, 1:hist + 1].detach()) ** 2).mean(); loss.backward()
    f_train = count(train_step); jepa.zero_grad(); jepa.eval()
    # planning call: num_samples x horizon candidates through the predictor, forward + backward w.r.t. the actions (GD planner), top-level samples 300, horizon 5 (ant_l3)
    S, Hz = 300, 5
    h0 = segment_states_and_actions(jepa, emb[:1], act[:1], seg[:1], d_max)[0][:, :1].expand(S, 1, -1).contiguous()
    with torch.no_grad(): c1 = segment_states_and_actions(jepa, emb[:1], act[:1], seg[:1], d_max)[1][:, :1]
    cond = torch.nn.Parameter(c1.expand(S, Hz, -1).clone())
    def plan_iter():
        x = h0; outs = []
        for t in range(Hz): x = jepa.predict(x, cond[:, t:t + 1]); outs.append(x)
        torch.stack(outs).pow(2).mean().backward()
    f_plan = count(plan_iter)
    enc_params = sum(p.numel() for p in jepa.action_encoder.parameters()); pred_params = sum(p.numel() for p in jepa.predictor.parameters())
    print(f"{label}: train step (B=128, hist 3) {f_train/1e9:.2f} GFLOP | one GD iteration at the top level (300 samples x horizon 5) {f_plan/1e9:.2f} GFLOP | params: action encoder {enc_params/1e3:.0f}k, predictor {pred_params/1e6:.2f}M", flush=True)
