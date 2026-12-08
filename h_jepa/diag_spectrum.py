"""Spectral diagnostic of the level-1 and level-2 latents of trained H-JEPA models (Oct 26, joint-training question).
usage: diag_spectrum.py ENV NAME:OBJECT_CKPT:CONFIG_YAML [...]   -- caches level-1 and level-2 streams over validation episodes with l3_cache.py
(if absent), then per level: covariance eigenvalues of the latent, effective rank exp(H(p)) with p the normalised spectrum, participation ratio,
variance share of the top 10/50 of 384 dims; and the same for the latent DISPLACEMENT over 1, 2 and 3 steps of that level (the 'against length'
axis).  Merges into results/diag/spectrum.json."""
import json, os, sys, subprocess, numpy as np, torch
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; specs = sys.argv[2:]; dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = f"{H}/results/diag/spectrum.json"; res = json.load(open(OUT)) if os.path.exists(OUT) else {}
NEP = int(os.environ.get("SPEC_EPS", 300))
def spectrum(X):
    X = X.float(); X = X - X.mean(0, keepdim=True); C = X.T @ X / (X.shape[0] - 1); ev = torch.linalg.eigvalsh(C).clamp_min(0).flip(0); p = ev / ev.sum()
    H_ = -(p[p > 0] * p[p > 0].log()).sum(); return {"eff_rank": float(H_.exp()), "participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()), "top10_share": float(p[:10].sum()), "top50_share": float(p[:50].sum()),
            "total_var": float(ev.sum()), "spectral_entropy": float(H_), "eigs_top64": [float(v) for v in ev[:64]], "n": int(X.shape[0])}
for spec in specs:
    name, obj, cfg = spec.split(":"); r = {"env": env}
    for level in [int(x) for x in os.environ.get("SPEC_LEVELS", "1 2").split()]:   # Nov 1: SPEC_LEVELS="1 2 3" adds the level-3 latent of 3-level models
        cache = f"{H}/l3cache/spec_{name}_l{level}_val.pt"
        if not os.path.exists(cache):
            subprocess.run([sys.executable, "l3_cache.py", "--split", "val", "--pretrained", obj, "--config", cfg, "--out", cache, "--level", str(level), "--max_episodes", str(NEP)], check=True)
        d = torch.load(cache, map_location="cpu", weights_only=False); emb = d["emb"].to(dev).float(); offs = [int(o) for o in d["offsets"]]
        r[f"level{level}"] = {"latent": spectrum(emb)}
        for k in (1, 2, 3):   # displacements over k steps of this level, within episodes
            idx = torch.cat([torch.arange(a, b - k, device=dev) for a, b in zip(offs[:-1], offs[1:]) if b - a > k]); D = emb[idx + k] - emb[idx]
            r[f"level{level}"][f"disp{k}"] = spectrum(D)
        print(name, "level", level, {k: round(v, 2) for k, v in r[f"level{level}"]["latent"].items() if isinstance(v, float) and k != "total_var"}, flush=True)
    res[f"{env}/{name}"] = r; json.dump(res, open(OUT, "w"), indent=1)
print("saved", OUT)
