"""Train a third H-JEPA level on top of FROZEN pretrained levels 1-2, from the level-2 cache written by l3_cache.py.

Level 3 sees segments of level-2 steps (one level-2 step = stride-2 level-1 blocks = 10 frames): boundary states h_k = enc3(z2[b_k]),
macro-action = pooled level-2 macro-action embeddings of the segment, plus the duration embedding and duration head of the
segmented pipeline.  Boundaries come from a BoundaryTable in level-2 steps: fixed stride, the error rule on level 2's one-step
prediction error, or the split rule on level 3's own chained error; rule/split tables are refreshed after every epoch.
The saved object is a 3-level HJEPA that the official planning evaluation loads unchanged (config/eval/ant_l3).

    python train_l3.py --name l3_fixed2 --mode fixed --stride 2
    python train_l3.py --name l3_rule13 --mode rule --d_min 1 --d_max 3 --target_mean 2
    python train_l3.py --name l3_split2 --mode split --stride 2 --d_min 1 --d_max 2 --quantile 0.75
"""
import argparse, json, math, os, shutil, sys, time
import numpy as np, torch
from torch.nn import functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
import stable_pretraining  # noqa: F401  (registers the ${eval:} resolver)
from hjepa_utils import create_world_model
from models.jepa import segment_states_and_actions
from segmentation import BoundaryTable, rule_boundaries, split_boundaries


# ----------------------------------------------------------------------------------------------------------------- cache
class Cache:
    """Flat fp16 level-2 streams on the GPU with per-episode offsets."""

    def __init__(self, path, device):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.eps = [int(e) for e in d["eps"]]; self.T2 = {int(e): int(t) for e, t in zip(d["eps"], d["T2"])}
        self.off = {int(e): int(o) for e, o in zip(d["eps"], d["offsets"][:-1])}
        self.emb = d["emb"].to(device); self.act = d["act"].to(device); self.device = device

    def span(self, starts, length):
        """starts (B,) flat indices -> (B, length, D) float32 for both streams."""
        idx = starts[:, None] + torch.arange(length, device=self.device)[None]
        return self.emb[idx].float(), self.act[idx].float()

    def episode(self, ep):
        o, T = self.off[ep], self.T2[ep]; return self.emb[o : o + T].float(), self.act[o : o + T].float()


def flat_starts(cache, items):
    """(ep, k) items of a table -> flat start index of boundary k; items whose span leaves the episode are the caller's job."""
    return torch.tensor([cache.off[ep] + int(b) for ep, b in items], device=cache.device, dtype=torch.long)


# ------------------------------------------------------------------------------------------------------------ rule passes
@torch.no_grad()
def cached_error_pass(jepa2, cache, history=3, batch_eps=64):
    """{episode: e (T2,)}: teacher-forced one-step error of the frozen level 2 along each episode (e[0] = nan)."""
    out = {}
    for i in range(0, len(cache.eps), batch_eps):
        eps = cache.eps[i : i + batch_eps]; Ts = [cache.T2[e] for e in eps]; Tm = max(Ts)
        embs, acts = [], []
        for e, T in zip(eps, Ts):
            em, ac = cache.episode(e)
            embs.append(torch.cat([em, em[-1:].expand(Tm - T, -1)]) if T < Tm else em)
            acts.append(torch.cat([ac, ac[-1:].expand(Tm - T, -1)]) if T < Tm else ac)
        emb, act = torch.stack(embs), torch.stack(acts)
        err = torch.full((len(eps), Tm), float("nan"), device=emb.device)
        for t in range(1, Tm):
            s = max(0, t - history); pred = jepa2.predict(emb[:, s:t], act[:, s:t])[:, -1]
            err[:, t] = ((pred - emb[:, t]) ** 2).mean(-1)
        for e, T, row in zip(eps, Ts, err.cpu().numpy()): out[e] = row[:T]
    return out


@torch.no_grad()
def cached_split_pass(jepa3, cache, table, d_max, batch=512):
    """{episode: (e4 - e2) / e2 per boundary k}: level 3's one-step error at b_{k+1} (e2) vs its chained two-step error at b_{k+2}."""
    triples = [(ep, k) for ep, b in table.bounds.items() for k in range(len(b) - 2)]
    delta = {ep: np.zeros(max(0, len(b) - 2)) for ep, b in table.bounds.items()}
    L = 2 * d_max + 1
    for i in range(0, len(triples), batch):
        tr = triples[i : i + batch]
        starts = flat_starts(cache, [(ep, table.bounds[ep][k]) for ep, k in tr])
        # clamp the span inside the cache; positions past b_{k+2} are never read (segment lengths bound the gathers)
        starts = torch.minimum(starts, torch.tensor(cache.emb.shape[0] - L, device=cache.device))
        lens = torch.tensor([(int(table.bounds[ep][k + 1] - table.bounds[ep][k]), int(table.bounds[ep][k + 2] - table.bounds[ep][k + 1])) for ep, k in tr], device=cache.device)
        emb, act = cache.span(starts, L)
        h, c, _ = segment_states_and_actions(jepa3, emb, act, lens, d_max)
        p1 = jepa3.predict(h[:, :1], c[:, :1])[:, -1]; e2 = ((p1 - h[:, 1]) ** 2).mean(-1)
        p2 = jepa3.predict(torch.stack([h[:, 0], p1], 1), c[:, :2])[:, -1]; e4 = ((p2 - h[:, 2]) ** 2).mean(-1)
        d = ((e4 - e2) / e2.clamp(min=1e-8)).cpu().numpy()
        for (ep, k), v in zip(tr, d): delta[ep][k] = v
    return delta


def build_table(a, model, cache, prev=None):
    n_steps = {e: cache.T2[e] for e in cache.eps}
    if a.mode == "fixed":
        return BoundaryTable.fixed(n_steps, a.stride)
    if a.mode == "rule":
        if model is None: return BoundaryTable.fixed(n_steps, a.stride)
        err = cached_error_pass(model.get_level(2), cache)
        return rule_boundaries(err, n_steps, a.ema_decay, a.quantile, a.d_min, a.d_max, a.target_mean)
    if a.mode == "split":
        base = BoundaryTable.fixed(n_steps, a.stride)
        if model is None: return base
        delta = cached_split_pass(model.get_level(3), cache, base, a.d_max)
        return split_boundaries(base, delta, a.quantile, a.target_mean, a.d_min)
    if a.mode == "random":                                       # HWM-style: i.i.d. random lengths from a chosen histogram, redrawn every epoch
        hist = {int(k): float(v) for k, v in (kv.split(":") for kv in a.hist.replace(";", ",").split(","))}      # ";" separators survive Slurm --export
        seed = getattr(a, "_refresh_seed", 0); a._refresh_seed = seed + 1
        return BoundaryTable.random_lengths(n_steps, hist, seed)
    if a.mode == "split_random":                                 # control: the split rule's histogram with random cut positions
        base = BoundaryTable.fixed(n_steps, a.stride)
        if model is None: return base
        rng = np.random.default_rng(getattr(a, "_refresh_seed", 0)); a._refresh_seed = getattr(a, "_refresh_seed", 0) + 1
        delta = {ep: rng.random(max(0, len(b) - 2)) for ep, b in base.bounds.items()}
        return split_boundaries(base, delta, a.quantile, a.target_mean, a.d_min)
    raise ValueError(a.mode)


# ------------------------------------------------------------------------------------------------------------- training
def table_items(table, cache, span, n_segments=3):
    items, lens = [], []
    for ep, b in table.bounds.items():
        T = cache.T2[ep]
        for k in range(len(b) - n_segments):
            if b[k] + span <= T:
                items.append((ep, int(b[k]))); lens.append([int(b[k + j + 1] - b[k + j]) for j in range(n_segments)])
    return flat_starts(cache, items), torch.tensor(lens, device=cache.device, dtype=torch.long)


def level3_losses(jepa3, sigreg, emb, act, seg_len, a, history=3):
    h, c, latent = segment_states_and_actions(jepa3, emb, act, seg_len, a.d_max)          # (B, 4, D), (B, 3, D), (B, 3, 4)
    pred = jepa3.predict(h[:, :history], c[:, :history])
    pred_loss = F.mse_loss(pred, h[:, 1 : history + 1])
    sig = sigreg(h.flatten(2).transpose(0, 1))
    logits = jepa3.dur_head(torch.cat([h[:, :-1], jepa3.action_embed(latent)], -1).reshape(-1, 2 * h.shape[-1]))   # planning-time input: no duration embedding (c leaks the true length)
    target = (seg_len - a.d_min).reshape(-1).clamp(0, logits.shape[-1] - 1)
    dur_loss = F.cross_entropy(logits, target); dur_acc = (logits.argmax(-1) == target).float().mean()
    loss = pred_loss + a.sigreg_weight * sig + a.dur_loss_weight * dur_loss
    return loss, dict(pred=pred_loss, sigreg=sig, dur=dur_loss, dur_acc=dur_acc), latent


@torch.no_grad()
def validate(jepa3, sigreg, cache, a, span, batch=1024, max_items=50000):
    table = BoundaryTable.fixed({e: cache.T2[e] for e in cache.eps}, a.stride)
    starts, lens = table_items(table, cache, span)
    if len(starts) > max_items:
        sel = torch.randperm(len(starts), device=starts.device, generator=None)[:max_items]; starts, lens = starts[sel], lens[sel]
    tot = {}; n = 0
    for i in range(0, len(starts), batch):
        emb, act = cache.span(starts[i : i + batch], span)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, parts, _ = level3_losses(jepa3, sigreg, emb, act, lens[i : i + batch], a)
        m = len(starts[i : i + batch]); n += m
        for k, v in parts.items(): tot[k] = tot.get(k, 0.0) + float(v) * m
    return {k: v / n for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--mode", choices=["fixed", "rule", "split", "split_random", "random"], required=True); ap.add_argument("--hist", default="1:0.34;2:0.33;3:0.33", help="random mode: length histogram (use ; between entries when passed through sbatch --export)")
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--d_min", type=int, default=None); ap.add_argument("--d_max", type=int, default=None)
    ap.add_argument("--target_mean", type=float, default=None); ap.add_argument("--quantile", type=float, default=0.75); ap.add_argument("--ema_decay", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--steps_per_epoch", type=int, default=71875); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sigreg_weight", type=float, default=None); ap.add_argument("--dur_loss_weight", type=float, default=0.1)
    ap.add_argument("--no_refresh", action="store_true")
    ap.add_argument("--pretrained", default=None); ap.add_argument("--cache", default=None); ap.add_argument("--val_cache", default=None)
    ap.add_argument("--config", default="ant_hjepa_l3"); ap.add_argument("--out_root", default=None); ap.add_argument("--log_every", type=int, default=500)
    a = ap.parse_args()
    home = os.environ["HJEPA_HOME"]
    a.pretrained = a.pretrained or f"{home}/ckpts/ant/ant_hjepa_l2/seed42/ant_hjepa_l2_object.ckpt"
    a.cache = a.cache or f"{home}/l3cache/train.pt"; a.val_cache = a.val_cache or f"{home}/l3cache/val.pt"
    if a.d_min is None: a.d_min = a.stride
    if a.d_max is None: a.d_max = a.stride
    run_dir = os.path.join(a.out_root or f"{home}/ckpts/ant", a.name, f"seed{a.seed}"); os.makedirs(os.path.join(run_dir, "segments"), exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cuda"

    # model: the official 3-level config with a segmented level 3; levels 1-2 copied from the pretrained 2-level model and frozen
    cfg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "train")
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        cfg = compose(config_name=a.config, overrides=[f"output_model_name={a.name}", f"seed={a.seed}"])
    OmegaConf.set_struct(cfg, False)
    cfg.level3.segmentation = OmegaConf.create(dict(mode=a.mode, stride=a.stride, d_min=a.d_min, d_max=a.d_max, target_mean=a.target_mean,
                                                    quantile=a.quantile, ema_decay=a.ema_decay, refresh=not a.no_refresh, dur_loss_weight=a.dur_loss_weight))
    cfg.level3.action_encoder.max_chunk = max(int(cfg.level3.action_encoder.max_chunk), a.d_max + 1)
    cfg.frozen_levels = [1, 2]; cfg.pretrained_base = a.pretrained; cfg.trainer.max_epochs = a.epochs
    if a.lr is None: a.lr = float(cfg.level3.lr)
    if a.sigreg_weight is None: a.sigreg_weight = float(cfg.level3.loss.embed.sigreg.weight)
    model, losses = create_world_model(cfg)
    base = torch.load(a.pretrained, map_location="cpu", weights_only=False)
    for L in (1, 2):
        model.get_level(L).load_state_dict(base.get_level(L).state_dict())
        for p in model.get_level(L).parameters(): p.requires_grad_(False)
    model.normalizer_artifact = base.normalizer_artifact
    model.to(dev); model.eval(); jepa3 = model.get_level(3); jepa3.train(); sigreg = losses["sigreg_level3"].to(dev)
    OmegaConf.save(cfg, os.path.join(run_dir, "config.yaml"))
    shutil.copy(os.path.join(os.path.dirname(a.pretrained), "normalizer.pt"), os.path.join(run_dir, "normalizer.pt"))

    cache = Cache(a.cache, dev); vcache = Cache(a.val_cache, dev)
    span = 1 + 3 * a.d_max
    table = build_table(a, None, cache)
    table.save(os.path.join(run_dir, "segments", "train_init.npz"))
    stats = table.stats(); stats["meta"] = table.meta
    json.dump(stats, open(os.path.join(run_dir, "segments", "stats_init.json"), "w"), indent=1)
    starts, lens = table_items(table, cache, span)
    print(f"{a.name}: mode {a.mode} d {a.d_min}..{a.d_max} stride {a.stride} | cache {len(cache.eps)} eps {cache.emb.shape} | initial table {stats} | "
          f"{len(starts)} training items | {a.epochs} x {a.steps_per_epoch} steps, batch {a.batch}, lr {a.lr}", flush=True)

    params = [p for p in jepa3.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=float(cfg.optimizer.weight_decay))
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    g = torch.Generator(device=dev); g.manual_seed(a.seed); step = 0; t0 = time.time(); first_epoch = 0
    resume_path = os.path.join(run_dir, "resume.pt")
    if os.path.exists(resume_path):                              # epoch-level resume (the job limit is shorter than 5 epochs)
        r = torch.load(resume_path, map_location=dev, weights_only=False)
        jepa3.load_state_dict(r["jepa3"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"]); g.set_state(r["gen"].cpu())
        table = BoundaryTable.load(r["table"]) if isinstance(r["table"], str) else r["table"]; starts, lens = table_items(table, cache, span)
        first_epoch, step = int(r["epoch"]), int(r["step"])
        print(f"resumed after epoch {first_epoch} (step {step}) from {resume_path}; {len(starts)} items", flush=True)
    for epoch in range(first_epoch, a.epochs):
        jepa3.train(); run = {}
        for it in range(a.steps_per_epoch):
            sel = torch.randint(len(starts), (a.batch,), device=dev, generator=g)
            emb, act = cache.span(starts[sel], span)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, parts, latent = level3_losses(jepa3, sigreg, emb, act, lens[sel], a)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, float(cfg.trainer.gradient_clip_val)); opt.step(); sched.step(); step += 1
            jepa3._update_latent_action_queue(latent.detach().float())
            for k, v in parts.items(): run[k] = run.get(k, 0.0) + float(v)
            if (it + 1) % a.log_every == 0:
                print(f"[Epoch {epoch}/{a.epochs}] step {it + 1}/{a.steps_per_epoch} " + " ".join(f"{k} {v / a.log_every:.4f}" for k, v in run.items()) +
                      f" lr {sched.get_last_lr()[0]:.2e} ({(time.time() - t0) / step * 1000:.0f} ms/step)", flush=True); run = {}
        jepa3.eval(); val = validate(jepa3, sigreg, vcache, a, span)
        print(f"epoch {epoch + 1}: val " + " ".join(f"{k} {v:.4f}" for k, v in val.items()), flush=True)
        json.dump(val, open(os.path.join(run_dir, "segments", f"val_ep{epoch + 1}.json"), "w"))
        torch.save(model, os.path.join(run_dir, f"{a.name}_epoch_{epoch + 1}_object.ckpt"))
        if a.mode in ("rule", "split", "split_random", "random") and not a.no_refresh and epoch + 1 < a.epochs:
            table = build_table(a, model, cache, prev=table); starts, lens = table_items(table, cache, span)
            table.save(os.path.join(run_dir, "segments", f"train_ep{epoch + 1}.npz")); stats = table.stats(); stats["meta"] = table.meta
            json.dump(stats, open(os.path.join(run_dir, "segments", f"stats_ep{epoch + 1}.json"), "w"), indent=1)
            print(f"segment refresh after epoch {epoch + 1}: {stats}; {len(starts)} items", flush=True)
        tpath = os.path.join(run_dir, "segments", f"table_after_ep{epoch + 1}.npz"); table.save(tpath)
        torch.save({"jepa3": jepa3.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": g.get_state(), "table": tpath,
                    "epoch": epoch + 1, "step": step}, resume_path + ".tmp"); os.replace(resume_path + ".tmp", resume_path)
    model.eval(); torch.save(model, os.path.join(run_dir, f"{a.name}_object.ckpt"))
    open(os.path.join(run_dir, "DONE"), "w").write(f"{time.ctime()} steps={step}\n")
    print(f"saved {run_dir}/{a.name}_object.ckpt ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
