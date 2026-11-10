"""FLOPs of the lifted level 3 against the old-chunking level 3 (2026-11-09, user request): (a) one training step (forward + backward of the
level-3 predictor and macro-action encoder on a batch of 128 windows, history 3) and (b) one planning call (predictor forward+backward over
num_samples x horizon candidates, as the GD planner does per iteration).  Uses torch.utils.flop_counter on the real models and caches."""
import sys, os, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.flop_counter import FlopCounterMode
from train_l3 import Cache
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; dev = "cuda"
ARMS = {"lifted fixed 4 (l3d_fixed4_wh)": ("ant/l3d_fixed4_wh", f"{H}/l3cache/dense_l2uni_val.pt", 4, 7),
        "lifted uniform 1-7 (l3d_uni7_wh)": ("ant/l3d_uni7_wh", f"{H}/l3cache/dense_l2uni_val.pt", 4, 7),
        "old chunking fixed 2 on our level 2 (l3s_fixed2_wh)": ("ant/l3s_fixed2_wh", f"{H}/l3cache/l2uni_std_val.pt", 2, 2),
        "old chunking uniform 1-3 on authors' level 2 (l3_rand_uni)": ("ant/l3_rand_uni", f"{H}/l3cache/val.pt", 2, 3)}
def count(fn):
    fc = FlopCounterMode(display=False)
    with fc: fn()
    return fc.get_total_flops()
for label, (run, cache_path, held, d_max) in ARMS.items():
    name = run.split("/")[1]; m = torch.load(f"{H}/ckpts/{run}/seed42/{name}_object.ckpt", map_location="cpu", weights_only=False).to(dev); jepa = m.get_level(3)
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
