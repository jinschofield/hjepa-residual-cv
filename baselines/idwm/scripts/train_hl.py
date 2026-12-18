"""Train the ID-WM high-level model f_hi(s_{t+Delta} | s_t, Delta) as a conditional DDPM with a CDiT denoiser (Sec 3.1.1, Eq. 2).

Data: --kind native (SD-VAE latents from encode_pusht.py; Delta in frameskipped steps, pairs t -> t + Delta*5 env steps) or
      --kind vector (an H-JEPA level-1 cache; Delta in 5-step blocks; latents normalised by the cache's mean/std).
Optimiser (Table 9, "all environments"): AdamW lr 1e-4, weight decay 0.1, 200 linear warm-up steps, then constant.
EMA of the weights (decay --ema 0.9999, NWM train.py update_ema; the paper states none for ID-WM) is what the planner loads. Gradient-norm
clip --clip 10 (NWM config grad_clip_val: 10.0). Data: --kind native latents include the four 90-degree rotations (Sec 4.6) when the
training file was encoded with --rotations 4.
Resumable: <out>/last.pt every --ckpt_min minutes (model, EMA, optimiser, step, RNG); EMA snapshots <out>/ema_<step>.pt at --keep steps;
<out>/final.pt at the end. Validation diffusion loss on a fixed set of --val pairs every --val_every steps (fixed noise and timesteps).
Usage: train_hl.py --kind native --data latents_train.pt --val_data latents_val.pt --out DIR [--size S --steps 100000 --batch 256]"""
import argparse, copy, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from idwm.cdit import CDiT
from idwm.diffusion import Diffusion
from idwm.data import NativeLatents, VectorCache
from idwm.common import FRAMESKIP

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["native", "vector"], default="native"); ap.add_argument("--data", required=True); ap.add_argument("--val_data", default=None)
ap.add_argument("--out", required=True); ap.add_argument("--size", default="S"); ap.add_argument("--patch", type=int, default=1); ap.add_argument("--n_tok", type=int, default=8)
ap.add_argument("--delta", type=int, default=5, help="subgoal radius in frameskipped steps (native: x5 env steps) or blocks (vector)")
ap.add_argument("--timesteps", type=int, default=250); ap.add_argument("--ddim_steps", type=int, default=25)
ap.add_argument("--steps", type=int, default=100000); ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--wd", type=float, default=0.1); ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--ema", type=float, default=0.9999); ap.add_argument("--clip", type=float, default=10.0); ap.add_argument("--keep", default="20000,50000,100000"); ap.add_argument("--ckpt_min", type=float, default=10.0)
ap.add_argument("--val", type=int, default=2048); ap.add_argument("--val_every", type=int, default=2000); ap.add_argument("--log_every", type=int, default=500)
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--amp", type=int, default=1)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); dev = torch.device(a.device); torch.manual_seed(a.seed)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

if a.kind == "native":
    tr = NativeLatents(a.data, dev); va = NativeLatents(a.val_data, dev) if a.val_data else None; d_off = a.delta * FRAMESKIP
    mean = std = None; shape = tr.shape
else:
    tr = VectorCache(a.data, dev); va = VectorCache(a.val_data, dev) if a.val_data else None; d_off = a.delta
    mean, std = tr.mean, tr.std; shape = tr.shape
norm = (lambda x: x) if mean is None else (lambda x: (x - mean) / std)
starts = tr.hl_starts(d_off)
print(f"train: {len(starts)} pairs at offset {d_off}, latent {shape}; source {getattr(tr, 'source', a.data)}", flush=True)

cdit_cfg = dict(size=a.size, latent_shape=shape, patch=a.patch, n_tok=a.n_tok, max_delta=32)
net = CDiT(**cdit_cfg).to(dev); ema = copy.deepcopy(net).eval().requires_grad_(False); diff = Diffusion(a.timesteps, a.ddim_steps)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
print(f"CDiT-{a.size}: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters", flush=True)
step = 0; g = torch.Generator(device=dev); g.manual_seed(a.seed); hist = []
last_path = os.path.join(a.out, "last.pt")
if os.path.exists(last_path):
    ck = torch.load(last_path, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); step = ck["step"]; hist = ck.get("hist", [])
    g.set_state(ck["gen"].cpu()); print(f"resumed at step {step}", flush=True)

vset = None
if va is not None:
    vs = va.hl_starts(d_off); vg = torch.Generator(device=dev); vg.manual_seed(0)
    sel = vs[torch.randperm(len(vs), generator=vg, device=dev)[: a.val]]
    s0, s1 = va.hl_batch(sel, d_off); vt = torch.randint(0, diff.K, (len(sel),), generator=vg, device=dev); ve = torch.randn(s1.shape, generator=vg, device=dev)
    vset = (norm(s0), norm(s1), vt, ve)


def val_loss(m):
    if vset is None: return float("nan")
    s0, s1, t, e = vset; out = 0.0
    with torch.no_grad():
        for i in range(0, len(t), 512):
            kv = m.embed_context(s0[i : i + 512]); d = torch.full((len(t[i : i + 512]),), a.delta, device=dev, dtype=torch.long)
            out += ((m(diff.q_sample(s1[i : i + 512], t[i : i + 512], e[i : i + 512]), t[i : i + 512], kv, d) - e[i : i + 512]) ** 2).mean().item() * len(t[i : i + 512])
    return out / len(t)


def save(path, final=False):
    ck = {"cdit_cfg": cdit_cfg, "ema": ema.state_dict(), "num_timesteps": a.timesteps, "ddim_steps": a.ddim_steps, "delta": a.delta, "kind": a.kind,
          "mean": mean.cpu() if mean is not None else None, "std": std.cpu() if std is not None else None, "step": step, "args": vars(a), "hist": hist}
    if not final: ck.update(model=net.state_dict(), opt=opt.state_dict(), gen=g.get_state())
    tmp = path + ".tmp"; torch.save(ck, tmp); os.replace(tmp, path)


keep = {int(k) for k in a.keep.split(",") if k}
t0 = tlast = time.time(); run = 0.0
ac = torch.autocast("cuda", dtype=torch.bfloat16) if (a.amp and dev.type == "cuda") else torch.autocast("cpu", enabled=False)
while step < a.steps:
    for pg in opt.param_groups: pg["lr"] = a.lr * min(1.0, (step + 1) / max(1, a.warmup))
    idx = starts[torch.randint(len(starts), (a.batch,), device=dev, generator=g)]
    s0, s1 = tr.hl_batch(idx, d_off); s0, s1 = norm(s0), norm(s1)
    d = torch.full((a.batch,), a.delta, device=dev, dtype=torch.long)
    with ac:
        kv = net.embed_context(s0)
        loss = diff.loss(lambda x, t: net(x, t, kv, d).float(), s1, generator=g)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip); opt.step()
    with torch.no_grad():
        for pe, pn in zip(ema.parameters(), net.parameters()): pe.mul_(a.ema).add_(pn.detach(), alpha=1 - a.ema)
    step += 1; run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
    if step % a.log_every == 0: print(f"step {step}: loss {run:.4f} lr {opt.param_groups[0]['lr']:.2e} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if step % a.val_every == 0 or step == a.steps:
        vl, vle = val_loss(net), val_loss(ema); hist.append({"step": step, "train": run, "val": vl, "val_ema": vle}); print(f"VAL step {step}: model {vl:.4f} ema {vle:.4f}", flush=True)
    if step in keep: save(os.path.join(a.out, f"ema_{step}.pt"), final=True)
    if time.time() - tlast > 60 * a.ckpt_min: save(last_path); tlast = time.time()
save(last_path); save(os.path.join(a.out, "final.pt"), final=True)
json.dump(hist, open(os.path.join(a.out, "curve.json"), "w"), indent=1)
print(f"done: {step} steps, {(time.time() - t0) / 60:.1f} min", flush=True)
