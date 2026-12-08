"""Post-hoc predicted-performance-error head (Nov 15, after Meirhaeghe, J. Neurosci. 2026): fit, on a frozen checkpoint, a small head that
predicts log of the squared error the level's predictor will make one step ahead, from the state it leaves and the conditioning it is given,
and save a copy of the checkpoint with the head attached (ppe_lambda = 0: the planning-time weight is set by the twin builder, e.g. "2p1").

Segmented level (has seg_d_max): windows of HIST segments of the held length, inputs (h_t, c_t) from segment_states_and_actions, target the
error of predict(h[:, :HIST], c[:, :HIST])[:, -1] against h[:, HIST].  Plain level (level 1, or the authors' level 2): consecutive cache steps,
inputs (emb_t, act_t) with the cache's action stream (the predictor's own conditioning), context = --hist steps, target emb_{t+1}.
Usage: fit_ppe_head.py <env> <run> <train cache> <val cache> <out run> [--level 2 --held 2 --hist 3 --steps 3000 --batch 1024 --lr 1e-3]"""
import sys, os, json, shutil, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache
from models.jepa import segment_states_and_actions
ap = argparse.ArgumentParser(); ap.add_argument("env"); ap.add_argument("run"); ap.add_argument("cache"); ap.add_argument("val_cache"); ap.add_argument("out")
ap.add_argument("--level", type=int, default=2); ap.add_argument("--held", type=int, default=2); ap.add_argument("--hist", type=int, default=3)
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=1024); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--max_windows", type=int, default=400000)
a = ap.parse_args(); H = os.environ.get("HJEPA_HOME", "/scratch/js16012/hjepa_home"); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
src = f"{H}/ckpts/{a.env}/{a.run}/seed42"; m = torch.load(f"{src}/{a.run}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval(); jepa = m.get_level(a.level)
segmented = hasattr(jepa, "seg_d_max"); d = a.held if segmented else 1; HIST = a.hist; span = (HIST + 1) * d + 1 if segmented else HIST + 1
for p in jepa.parameters(): p.requires_grad_(False)


def windows(cache, max_n):
    items = [(e, s) for e in cache.eps for s in range(0, cache.T2[e] - span + 1, d)]
    g = torch.Generator().manual_seed(0); perm = torch.randperm(len(items), generator=g)[:max_n]
    return torch.tensor([cache.off[items[i][0]] + items[i][1] for i in perm], device=cache.device, dtype=torch.long)


@torch.no_grad()
def batch(cache, st):
    """-> h_in (B, D), c_in (B, Dc), log target error (B,)"""
    emb, act = cache.span(st, span); B = len(st)
    if segmented:
        seg = torch.full((B, HIST + 1), d, device=dev, dtype=torch.long)
        h, c, u = segment_states_and_actions(jepa, emb, act, seg, int(jepa.seg_d_max)); h, c = h.float(), c.float()
        pred = jepa.predict(h[:, :HIST], c[:, :HIST])
        if getattr(jepa, "factored", False): pred = jepa.factored_combine(h[:, :HIST], u[:, :HIST].float(), seg[:, :HIST], pred)
        e = ((pred[:, -1].float() - h[:, HIST]) ** 2).sum(-1); return h[:, HIST - 1], c[:, HIST - 1], torch.log(e + 1e-6)
    pred = jepa.predict(emb[:, :HIST], act[:, :HIST])[:, -1].float(); e = ((pred - emb[:, HIST].float()) ** 2).sum(-1)
    return emb[:, HIST - 1].float(), act[:, HIST - 1].float(), torch.log(e + 1e-6)


tr = Cache(a.cache, dev); va = Cache(a.val_cache, dev); st_tr = windows(tr, a.max_windows); st_va = windows(va, 20000)
h0, c0, _ = batch(tr, st_tr[:8]); jepa.configure_ppe(h0.shape[-1], c0.shape[-1], detach=True, lam=0.0); jepa.to(dev)
opt = torch.optim.Adam(jepa.ppe_head.parameters(), lr=a.lr); g = torch.Generator(device=dev); g.manual_seed(0)
print(f"{a.env} {a.run} level {a.level} ({'segmented, held %d' % d if segmented else 'plain'}): {len(st_tr)} train windows, {len(st_va)} val windows, in {h0.shape[-1]}+{c0.shape[-1]}", flush=True)
for it in range(a.steps):
    idx = torch.randint(len(st_tr), (a.batch,), device=dev, generator=g); h, c, y = batch(tr, st_tr[idx])
    pred = jepa.ppe(h[:, None], c[:, None])[:, 0]; loss = F.smooth_l1_loss(pred, y); opt.zero_grad(); loss.backward(); opt.step()
    if it % 500 == 0 or it == a.steps - 1: print(f"  step {it}: loss {loss.item():.4f}", flush=True)
# held-out quality: correlation and R^2 of the log-error prediction, and the spread of the target
jepa.eval(); P, Y = [], []
with torch.no_grad():
    for i in range(0, len(st_va), 2048):
        h, c, y = batch(va, st_va[i : i + 2048]); P.append(jepa.ppe(h[:, None], c[:, None])[:, 0]); Y.append(y)
P, Y = torch.cat(P), torch.cat(Y); r = float(torch.corrcoef(torch.stack([P, Y]))[0, 1]); r2 = float(1 - ((P - Y) ** 2).mean() / Y.var())
print(f"held-out: corr {r:.3f}, R2 {r2:.3f}, target log-error mean {Y.mean():.2f} sd {Y.std():.2f}, predicted sd {P.std():.2f}", flush=True)
dst = f"{H}/ckpts/{a.env}/{a.out}/seed42"; os.makedirs(dst, exist_ok=True)
torch.save(m.cpu(), f"{dst}/{a.out}_object.ckpt")
for f in ("normalizer.pt", "config.yaml"):
    if os.path.exists(f"{src}/{f}"): shutil.copy(f"{src}/{f}", dst)
json.dump({"src": a.run, "level": a.level, "held": d, "hist": HIST, "corr": r, "r2": r2, "y_mean": float(Y.mean()), "y_sd": float(Y.std()), "p_sd": float(P.std()), "n_train": int(len(st_tr))}, open(f"{dst}/ppe_fit.json", "w"), indent=1)
open(f"{dst}/DONE", "w").write(f"ppe head fitted post hoc from {a.run} (level {a.level}); held-out corr {r:.3f}\n"); print("saved", f"{dst}/{a.out}_object.ckpt")
