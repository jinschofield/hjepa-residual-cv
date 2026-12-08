"""Successor-feature probe for random-length level-2 predictors (predictor-only arms on the frozen pretrained level 1).

For a start state z_t and the macro-action pooled from the first c level-1 actions (c = 1..3), condition the predictor on duration d
(d = 1..3) and measure the squared error of its prediction against the true states z_{t+k}, k = 1..5, and against the histogram-weighted
average of futures  m_pi = sum_k pi_k z_{t+k}  (pi = the arm's training histogram; a successor-feature-like target).
A k-step predictor: argmin_k follows d, sharp minimum.  A successor-feature-like predictor: flat profile, closest to m_pi, insensitive to d.
Usage: HJEPA_HOME=... python diag_sf_probe.py <env ant|pusht> <run> [<run> ...]      (runs under ckpts/<env>/<run>/seed42)"""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
H = os.environ["HJEPA_HOME"]; dev = "cuda"; env = sys.argv[1]; runs = sys.argv[2:]
vc = Cache(f"{H}/l3cache/{'l1_val.pt' if env == 'ant' else 'pusht_l1_val.pt'}", dev)
K = 5; S = K + 1                                                                                   # span: state t and 5 futures
starts = torch.cat([torch.arange(vc.off[e], vc.off[e] + vc.T2[e] - S + 1, device=dev) for e in vc.eps if vc.T2[e] >= S])
g = torch.Generator(device="cpu").manual_seed(0); starts = starts[torch.randperm(len(starts), generator=g)[:4000].to(dev)]
HISTS = {"short": {1: .6, 2: .3, 3: .1}, "uni": {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}, "long": {1: .1, 2: .3, 3: .6}}
rep = {}
for run in runs:
    m = torch.load(f"{H}/ckpts/{env}/{run}/seed42/{run}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); j2 = m.get_level(2); d_max = int(j2.seg_d_max)
    pi = next((h for k, h in HISTS.items() if k in run), HISTS["uni"])
    with torch.no_grad():
        emb, act = vc.span(starts, S); B = emb.shape[0]
        hs = j2.encoder.encode_info({"x": emb}, key="x")["embed"].view(B, S, -1)                        # level-2 states at t .. t+5
        h0, fut = hs[:, 0], hs[:, 1:]                                                                   # (B, D), (B, 5, D)
        m_pi = sum(pi[k] * fut[:, k - 1] for k in pi)                                                   # histogram-weighted average of futures
        out = {}
        for c in range(1, d_max + 1):
            offs = torch.arange(d_max, device=dev); valid = (offs < c)[None, None].expand(B, 1, d_max)
            chunks = torch.cat([act[:, :c], act.new_zeros(B, d_max - c, act.shape[-1])], 1)[:, None]    # (B, 1, d_max, Da) zero-padded
            latent = j2.action_encoder(chunks, ~valid)                                                  # (B, 1, macro)
            for d in range(1, d_max + 1):
                cond = j2.action_embed(latent) + j2.dur_embed(torch.full((B, 1, 1), d / d_max, device=dev))
                pred = j2.predict(h0[:, None], cond)[:, -1]                                             # (B, D)
                e_k = [float(((pred - fut[:, k]) ** 2).mean()) for k in range(K)]
                out[f"c{c}_d{d}"] = {"err_k": e_k, "err_mix": float(((pred - m_pi) ** 2).mean()), "argmin_k": int(np.argmin(e_k)) + 1,
                                     "sharpness": float(min(e_k[i] for i in range(K) if i != d - 1) / max(e_k[d - 1], 1e-12))}   # >1: minimum at d
        base = {"err_k_copy": [float(((h0 - fut[:, k]) ** 2).mean()) for k in range(K)], "err_mix_copy": float(((h0 - m_pi) ** 2).mean())}   # no-change baseline
    rep[run] = {"pi": pi, "n": int(B), "probe": out, "baseline": base}
    print(f"== {run} (pi {pi}, n={B})")
    print("   content c / duration d: err to z_{t+1..5} | err to mixture | argmin k | sharpness(min other / at d)")
    for key, v in out.items(): print(f"   {key}: {' '.join(f'{x:.4f}' for x in v['err_k'])} | {v['err_mix']:.4f} | k*={v['argmin_k']} | {v['sharpness']:.2f}")
    print(f"   copy-state baseline: {' '.join(f'{x:.4f}' for x in base['err_k_copy'])} | {base['err_mix_copy']:.4f}", flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(f"{H}/results/diag/sf_probe_{env}.json", "w"), indent=1); print("saved")
