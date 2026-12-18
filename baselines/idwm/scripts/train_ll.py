"""Train the ID-WM low-level model: DINO-WM's ViT predictor on SD-VAE latent patches with DINO-WM's proprio stream (Sec 3.1.2, Eq. 4;
Sec 4.6 "ID-WM uses DINO-WM as its low-level world model"; Tables 11-12; DESIGN.md 2.3).

Presets (idwm/dinowm.py):
  --preset wide   DINO-WM's own predictor config (conf/predictor/vit.yaml): depth 6, heads 16, mlp_dim 2048, dropout 0.1, emb_dropout 0;
                  visual patch embedded to 384 (DINOv2 ViT-S width), token 384 + 10 proprio + 10 action = 404.
  --preset narrow ID-WM Table 12: depth 6, heads 8, MLP 64, dropout 0; raw 4-channel patch, token 4 + 10 + 10 = 24.
Windows: num_hist + 1 = 4 frames at frameskip 5 from any start; 10-dim action per frame (5 env actions) and 4-dim proprio per frame, both
normalised by the TRAINING file's statistics (which include the four rotations). Teacher-forced next-frame loss (DINO-WM z_loss).
Optimiser: AdamW (torch default weight decay 0.01, as DINO-WM's torch.optim.AdamW), lr 5e-4 for predictor and encoders (Table 12;
DINO-WM predictor_lr = action_encoder_lr = 5e-4), batch 32 (DINO-WM). Resumable (<out>/last.pt every --ckpt_min minutes); <out>/final.pt.
At the end, <out>/check.json on validation windows: 1-step error, 5-step open-loop error from the current frame only and from 3 history
frames, the copy-last-frame baseline, and `select_mse` = mean of the two open-loop errors (visual latent MSE). The job trains both presets
and uses the one with the lower select_mse (selection on validation error, never on evaluation tasks). <out>/curve.json = the curve.
Usage: train_ll.py --data latents_train.pt --val_data latents_val.pt --out DIR --preset wide|narrow [--steps 200000 --batch 32]"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from idwm.dinowm import LowLevelWM
from idwm.data import NativeLatents
from idwm.common import FRAMESKIP

PRESETS = {"wide": dict(vis_dim=384, heads=16, mlp_dim=2048, dropout=0.1, emb_dropout=0.0),
           "narrow": dict(vis_dim=0, heads=8, mlp_dim=64, dropout=0.0, emb_dropout=0.0)}

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--val_data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--preset", choices=sorted(PRESETS), default="wide"); ap.add_argument("--depth", type=int, default=6)
ap.add_argument("--num_hist", type=int, default=3); ap.add_argument("--action_emb_dim", type=int, default=10); ap.add_argument("--proprio_emb_dim", type=int, default=10)
ap.add_argument("--no_proprio", action="store_true", help="drop DINO-WM's proprio stream (not used by the job)")
ap.add_argument("--steps", type=int, default=200000); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--ckpt_min", type=float, default=10.0); ap.add_argument("--val_every", type=int, default=5000); ap.add_argument("--log_every", type=int, default=1000)
ap.add_argument("--n_val", type=int, default=4096); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--amp", type=int, default=1)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); dev = torch.device(a.device); torch.manual_seed(a.seed); fs = FRAMESKIP; h = a.num_hist
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

tr = NativeLatents(a.data, dev); va = NativeLatents(a.val_data, dev)
va.act_mean, va.act_std = tr.act_mean, tr.act_std                                   # validation windows use the training statistics
use_prop = (not a.no_proprio) and tr.prop is not None and va.prop is not None
if use_prop: va.prop_mean, va.prop_std = tr.prop_mean, tr.prop_std
starts = tr.ll_starts(h, fs)
cfg = dict(latent_shape=tr.shape, action_dim=2 * fs, action_emb_dim=a.action_emb_dim, proprio_dim=int(tr.prop.shape[1]) if use_prop else 0,
           proprio_emb_dim=a.proprio_emb_dim, num_hist=h, depth=a.depth, **PRESETS[a.preset])
m = LowLevelWM(**cfg).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
print(f"train windows {len(starts)}; LowLevelWM[{a.preset}] width {m.width}, {sum(p.numel() for p in m.parameters()) / 1e6:.3f}M params, cfg {cfg}", flush=True)
g = torch.Generator(device=dev); g.manual_seed(a.seed); step = 0; hist = []; last_path = os.path.join(a.out, "last.pt")
if os.path.exists(last_path):
    ck = torch.load(last_path, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]; hist = ck.get("hist", []); g.set_state(ck["gen"].cpu()); print(f"resumed at {step}", flush=True)
ac = torch.autocast("cuda", dtype=torch.bfloat16) if (a.amp and dev.type == "cuda") else torch.autocast("cpu", enabled=False)

vg = torch.Generator(device=dev); vg.manual_seed(0); vs = va.ll_starts(h, fs); vsel = vs[torch.randperm(len(vs), generator=vg, device=dev)[: a.n_val]]


def batch(ds, t):
    z, act, p = ds.ll_batch(t, h, fs)
    return z, act, (p if use_prop else None)


def val_loss():
    m.eval(); out = {"loss": 0.0, "visual": 0.0, "proprio": 0.0}
    with torch.no_grad(), ac:
        for i in range(0, len(vsel), 512):
            z, act, p = batch(va, vsel[i : i + 512]); l, parts = m.loss(z, act, p, parts=True); n = len(z)
            out["loss"] += float(l) * n; out["visual"] += float(parts["visual"]) * n; out["proprio"] += float(parts["proprio"]) * n
    m.train()
    return {k: v / len(vsel) for k, v in out.items()}


def save(path, final=False):
    ck = {"cfg": cfg, "model": m.state_dict(), "act_mean": tr.act_mean.cpu(), "act_std": tr.act_std.cpu(), "preset": a.preset,
          "prop_mean": tr.prop_mean.cpu() if use_prop else None, "prop_std": tr.prop_std.cpu() if use_prop else None, "step": step, "args": vars(a), "hist": hist}
    if not final: ck.update(opt=opt.state_dict(), gen=g.get_state())
    torch.save(ck, path + ".tmp"); os.replace(path + ".tmp", path)


t0 = tlast = time.time(); run = None; m.train()
while step < a.steps:
    z, act, p = batch(tr, starts[torch.randint(len(starts), (a.batch,), device=dev, generator=g)])
    with ac:
        loss = m.loss(z, act, p)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
    run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
    if step % a.log_every == 0: print(f"step {step}: loss {run:.5f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if step % a.val_every == 0 or step == a.steps:
        vl = val_loss(); hist.append({"step": step, "train": run, **{"val_" + k: v for k, v in vl.items()}}); print(f"VAL step {step}: {json.dumps(vl)}", flush=True)
    if time.time() - tlast > 60 * a.ckpt_min: save(last_path); tlast = time.time()
save(last_path); save(os.path.join(a.out, "final.pt"), final=True)

# ---- open-loop check on validation windows (visual latent MSE; the selection metric between presets)
m.eval(); L = 5; res = {k: 0.0 for k in ("one_step_mse", "one_step_copy_mse", "rollout5_hist1_mse", "rollout5_hist3_mse", "rollout5_copy_mse")}
with torch.no_grad(), ac:
    sv = va.ll_starts(h + L - 1, fs); sel = sv[torch.randperm(len(sv), generator=vg, device=dev)[: min(a.n_val, len(sv))]]
    k = torch.arange(h + L, device=dev) * fs
    for i in range(0, len(sel), 256):
        s_ = sel[i : i + 256]; n = len(s_)
        Z = va.lat[s_[:, None] + k[None]].float()                                               # frames t, t+5, ..., t+5(h+L-1)
        j = s_[:, None, None] + (torch.arange(h + L - 1, device=dev) * fs)[None, :, None] + torch.arange(fs, device=dev)[None, None]
        A = ((va.act[j] - tr.act_mean) / tr.act_std).reshape(n, h + L - 1, -1)
        Pr = ((va.prop[s_[:, None] + k[None]] - tr.prop_mean) / tr.prop_std) if use_prop else None
        P = m.patches(Z)
        out = m.predict(m.tokens(m.obs_tokens(P[:, :h], Pr[:, :h] if use_prop else None), m.embed_actions(A[:, :h])))[:, -1:]
        one = m.vis_latent(out[..., : m.Dv])[:, 0]
        r1 = m.rollout(P[:, h - 1 : h], None, A[:, h - 1 : h - 1 + L], Pr[:, h - 1 : h] if use_prop else None)[:, -1]      # current frame only
        r3 = m.rollout(P[:, :h], A[:, : h - 1], A[:, h - 1 : h - 1 + L], Pr[:, :h] if use_prop else None)[:, -1]            # 3 history frames
        tgt = P[:, h - 1 + L]
        for key, v in (("one_step_mse", ((one - P[:, h]) ** 2).mean()), ("one_step_copy_mse", ((P[:, h - 1] - P[:, h]) ** 2).mean()),
                       ("rollout5_hist1_mse", ((r1 - tgt) ** 2).mean()), ("rollout5_hist3_mse", ((r3 - tgt) ** 2).mean()),
                       ("rollout5_copy_mse", ((P[:, h - 1] - tgt) ** 2).mean())):
            res[key] += float(v) * n
res = {key: v / len(sel) for key, v in res.items()}
res["ratio_hist1"] = res["rollout5_hist1_mse"] / res["rollout5_copy_mse"]; res["ratio_hist3"] = res["rollout5_hist3_mse"] / res["rollout5_copy_mse"]
res["select_mse"] = 0.5 * (res["rollout5_hist1_mse"] + res["rollout5_hist3_mse"])
res.update(preset=a.preset, n_windows=len(sel), proprio=use_prop, params=sum(p.numel() for p in m.parameters()))
json.dump(res, open(os.path.join(a.out, "check.json"), "w"), indent=1); json.dump(hist, open(os.path.join(a.out, "curve.json"), "w"), indent=1)
print("CHECK", json.dumps(res), flush=True)
