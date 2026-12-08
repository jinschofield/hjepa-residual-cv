"""Dense lifted level-2 stream (Nov 3, step 3).  For a 2-level model whose level 2 is segmented (trained on level-1 segments of
lengths 1..3), lift every level-1 step: emb2_dense[t] = level-2 encoder of the level-1 state at t; act2_dense[t] = level 2's
macro-action latent of the one-step segment t -> t+1.  The result is a level-2 stream at level-1 resolution, in the frozen trainer's
cache format, so a level 3 can be trained on it with segment lengths measured in level-1 steps.
usage: dense_l2_cache.py ENV MODEL IN_CACHE OUT_CACHE     (IN_CACHE: the level-1 cache, e.g. l3cache/l1_val.pt)"""
import os, sys, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from l3_cache import pack
from models.jepa import segment_states_and_actions
H = os.environ["HJEPA_HOME"]; env, model_name, cin, cout = sys.argv[1:5]; dev = "cuda" if torch.cuda.is_available() else "cpu"
m = torch.load(f"{H}/ckpts/{env}/{model_name}/seed42/{model_name}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j2 = m.get_level(2)
assert hasattr(j2, "seg_d_max") and int(j2.seg_d_min) <= 1, "level 2 must be a segmented level trained with 1-step segments"
vc = Cache(cin, dev); out = {}
with torch.no_grad():
    for i, ep in enumerate(vc.eps):
        emb, act = vc.episode(ep); T = emb.shape[0]
        if T < 2: continue
        # one-step segments t -> t+1 for t = 0..T-2, as a single window of n = T-1 segments (chunked to bound memory)
        e2, a2, last = [], [], None
        for s in range(0, T - 1, 512):
            n = min(512, T - 1 - s)
            seg = torch.ones(1, n, dtype=torch.long, device=dev)
            h, c, latent = segment_states_and_actions(j2, emb[None, s : s + n + 1], act[None, s : s + n + 1], seg, int(j2.seg_d_max))
            e2.append(h[0, :n]); a2.append(c[0]); last = h[0, n : n + 1]                 # c: level 2's conditioning of each one-step segment (macro-action embedding + length embedding), the stream the level above reads; h has n+1 boundary states
        e2 = torch.cat(e2 + [last]); a2 = torch.cat(a2 + [torch.zeros_like(a2[0][:1])])   # (T, D2), (T, macro): the final state has no outgoing segment
        out[int(ep)] = (e2.half().cpu(), a2.half().cpu())
        if i % 1000 == 0: print(f"  {i}/{len(vc.eps)} episodes", flush=True)
os.makedirs(os.path.dirname(cout), exist_ok=True); torch.save(pack(out), cout)
print("saved", cout, "episodes", len(out), "steps", sum(v[0].shape[0] for v in out.values()), "D2", next(iter(out.values()))[0].shape[1], "macro", next(iter(out.values()))[1].shape[1])
