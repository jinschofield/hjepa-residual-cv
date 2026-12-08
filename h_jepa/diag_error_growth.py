"""Error growth with the prediction horizon, per environment (2026-11-10; user: the length bias must follow a stated rule).
Two measurements on the validation cache with the seed-42 uniform level-2 model (equal training at every length) and its frozen level 1:
  (a) level 1 composed over k steps, teacher-forced on the recorded action embeddings, history 3: normalised error n1(k) = E||z^_{t+k}-z_{t+k}||^2 / Var(z)
      and the error relative to the true displacement r1(k) = E||z^-z||^2 / E||z_{t+k}-z_t||^2;
  (b) level 2, one segment of length d from a 3-segment history, the same two quantities n2(d), r2(d) on the level-2 latent.
Reports eps(s)/s, the error per lower-level step: the compounding-error criterion (falls with s -> bias long; rises -> bias short; flat -> uniform).
Usage: python diag_error_growth.py <env> <uniform run name> <val cache> <out json> [d_min d_max]"""
import sys, json, os, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from models.jepa import segment_states_and_actions, compose_lower
env, run, cache_path, out = sys.argv[1:5]; d_min, d_max = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (1, 3)
H = os.environ["HJEPA_HOME"]; dev = "cuda"; torch.manual_seed(0)
m = torch.load(f"{H}/ckpts/{env}/{run}/seed42/{run}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval()
j1, j2 = m.get_level(1), m.get_level(2); cache = Cache(cache_path, dev)
B, hist, start = 4096, 3, 3; L = start + 4 * d_max + 1   # four segments (3 history + 1 predicted) of up to d_max steps
rng = np.random.default_rng(0); eligible = [cache.off[e] + o for e in cache.eps if cache.T2[e] > L + 1 for o in range(0, cache.T2[e] - L - 1, max(1, (cache.T2[e] - L - 1) // 4))]
starts = torch.as_tensor(rng.choice(eligible, size=min(B, len(eligible)), replace=False), device=dev); B = len(starts)
emb, act = cache.span(starts, L); var1 = emb.reshape(-1, emb.shape[-1]).var(0).sum().item()
res = {"env": env, "run": run, "n_windows": B, "level1": {}, "level2": {}}
with torch.no_grad():
    for k in range(1, d_max + 1):                                                            # (a) level 1 composed over k steps
        st = torch.full((B,), start, device=dev, dtype=torch.long); n = torch.full((B,), k, device=dev, dtype=torch.long)
        zhat = compose_lower(j1, emb, act, st, n, d_max, history=hist); z = emb[:, start + k]; z0 = emb[:, start]
        err = ((zhat - z) ** 2).sum(-1).mean().item(); disp = ((z - z0) ** 2).sum(-1).mean().item()
        res["level1"][k] = {"n": err / var1, "r": err / disp, "n_per_step": err / var1 / k}
    for d in range(d_min, d_max + 1):                                                        # (b) level 2, one segment of length d after 3 of the same length
        seg = torch.full((B, hist + 1), d, device=dev, dtype=torch.long)                     # 4 segments: 3 history + 1 predicted
        h, c, _ = segment_states_and_actions(j2, emb[:, start - 3:], act[:, start - 3:], seg, d_max) if start >= 3 else segment_states_and_actions(j2, emb, act, seg, d_max)
        pred = j2.predict(h[:, :hist], c[:, :hist])[:, -1]; z = h[:, hist]; z0 = h[:, hist - 1]
        var2 = h.reshape(-1, h.shape[-1]).var(0).sum().item()
        err = ((pred - z) ** 2).sum(-1).mean().item(); disp = ((z - z0) ** 2).sum(-1).mean().item()
        res["level2"][d] = {"n": err / var2, "r": err / disp, "n_per_step": err / var2 / d}
json.dump(res, open(out, "w"), indent=1)
print(f"{env} ({run}, {B} windows)"); print("  level 1 composed k steps: " + " | ".join(f"k={k}: n {v['n']:.4f} r {v['r']:.3f} n/k {v['n_per_step']:.4f}" for k, v in res["level1"].items()))
print("  level 2 one segment d:   " + " | ".join(f"d={d}: n {v['n']:.4f} r {v['r']:.3f} n/d {v['n_per_step']:.4f}" for d, v in res["level2"].items()))
