"""Diagnostic control: keep only the lowest K levels of a trained HJEPA object so the lower levels can be planned alone.
python make_truncated.py SRC K  -> ckpts/<env>/<SRC>_l<K>only/seed42/<SRC>_l<K>only_object.ckpt (env from HJEPA_CKPT_ENV, default ant)."""
import os, shutil, sys, torch, torch.nn as nn
src, K = sys.argv[1], int(sys.argv[2]); H = os.environ["HJEPA_HOME"]; E = os.environ.get("HJEPA_CKPT_ENV", "ant")
dst = f"{src}_l{K}only"; s, t = f"{H}/ckpts/{E}/{src}/seed42", f"{H}/ckpts/{E}/{dst}/seed42"; os.makedirs(t, exist_ok=True)
m = torch.load(f"{s}/{src}_object.ckpt", map_location="cpu", weights_only=False); assert m.num_levels >= K
m.jepas = nn.ModuleList(list(m.jepas)[:K])
for a in ("embed_dims", "pixel_embed_dims", "proprio_embed_dims"):
    v = getattr(m, a, None)
    if isinstance(v, (list, tuple)) and len(v) > K: setattr(m, a, type(v)(v[:K]))
assert m.num_levels == K, m.num_levels
torch.save(m, f"{t}/{dst}_object.ckpt"); shutil.copy(f"{s}/normalizer.pt", t); shutil.copy(f"{s}/config.yaml", t); open(f"{t}/DONE", "w").write(f"levels 1-{K} of {src}\n"); print("saved", f"{t}/{dst}_object.ckpt")
