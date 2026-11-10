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
def upper_error_pass(a, cache):
    """Looking-up signal (Nov 6): the one-step error of a trained level above (a.upper_ckpt, level a.upper_level) along its own stream
    (a.upper_cache, one state per upper step), mapped down to the steps of `cache` by repeating each upper step over the lower steps it covers.
    Episodes missing from the upper cache get nan (the density rule treats nan as typical)."""
    if not hasattr(a, "_upper_err"):
        up = torch.load(a.upper_ckpt, map_location="cpu", weights_only=False).to(cache.device).eval(); uc = Cache(a.upper_cache, cache.device)
        a._upper_err = cached_error_pass(up.get_level(a.upper_level), uc); a._upper_T = dict(uc.T2); del up, uc
    out = {}
    for ep in cache.eps:
        T1 = cache.T2[ep]
        if ep not in a._upper_err: out[ep] = np.full(T1, np.nan); continue
        e2 = a._upper_err[ep]; T2 = len(e2); s = max(1, int(round(T1 / max(T2, 1))))
        idx = np.minimum(np.arange(T1) // s, T2 - 1); out[ep] = e2[idx]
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
    if a.mode in ("fixed", "fixed_phases"):
        return BoundaryTable.fixed(n_steps, a.stride)
    if a.mode == "rule":
        if model is None: return BoundaryTable.fixed(n_steps, a.stride)
        err = cached_error_pass(model.get_level(a.level - 1), cache)
        return rule_boundaries(err, n_steps, a.ema_decay, a.quantile, a.d_min, a.d_max, a.target_mean)
    if a.mode in ("hmatch", "snap", "hdens"):                                      # Nov 3: repaired error rules (the histogram-matched rule and the surprise-aligned grid)
        if model is None: return BoundaryTable.fixed(n_steps, a.stride)
        from segmentation import hmatch_boundaries, snap_boundaries, hdens_boundaries
        if getattr(a, "err_source", "lower") == "upper":                           # Nov 6: looking up: the level ABOVE's one-step error, brought down to the lower stream's steps
            err = upper_error_pass(a, cache)
        else:
            err = cached_error_pass(model.get_level(a.level - 1), cache)
        if a.mode == "hdens":
            hist = {int(k): float(v) for k, v in (kv.split(":") for kv in a.hist.replace(";", ",").split(","))}
            seed = getattr(a, "_refresh_seed", 0); a._refresh_seed = seed + 1
            zpre = None
            if getattr(a, "score_path", None):                                           # Nov 9 (UG-STR): decision-guided allocation from a precomputed per-step score
                if not hasattr(a, "_score_z"):
                    S = torch.load(a.score_path, map_location="cpu", weights_only=False); key = a.score_key
                    z = {int(e): np.asarray(S[int(e)][key], dtype=float) for e in cache.eps}
                    if a.score_shuffle_seed is not None:                                 # shuffled control: same score distribution, random assignment to steps
                        flat = np.concatenate([v for v in z.values()]); fin = np.isfinite(flat); vals = flat[fin].copy()
                        np.random.default_rng(a.score_shuffle_seed).shuffle(vals); flat[fin] = vals; o = 0
                        for e in z: n_ = len(z[e]); z[e] = flat[o : o + n_]; o += n_
                    a._score_z = z; print(f"score source {a.score_path}:{key}{' SHUFFLED' if a.score_shuffle_seed is not None else ''}: mean {np.nanmean(np.concatenate(list(z.values()))):.3f}", flush=True)
                zpre = a._score_z
            return hdens_boundaries(err, n_steps, hist, a.beta, seed, a.d_min, a.d_max, calibrate=not a.no_calib, z_precomputed=zpre)
        if a.mode == "snap": return snap_boundaries(err, n_steps, a.stride, a.ema_decay, 1, a.d_min, a.d_max)
        hist = {int(k): float(v) for k, v in (kv.split(":") for kv in a.hist.replace(";", ",").split(","))}
        seed = getattr(a, "_refresh_seed", 0); a._refresh_seed = seed + 1
        return hmatch_boundaries(err, n_steps, hist, a.beta, a.ema_decay, seed, a.d_min, a.d_max)
    if a.mode == "split":
        base = BoundaryTable.fixed(n_steps, a.stride)
        if model is None: return base
        delta = cached_split_pass(model.get_level(a.level), cache, base, a.d_max)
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


def residual_bases(jepa3, emb, act, seg_len, a):
    """E3(composed level-2 state) at the end of each of the first three segments, (B, 3, D): the frozen level 2 rolled through each
    segment from its true start state with the recorded level-2 action embeddings (compose_lower)."""
    B = seg_len.shape[0]; cum = torch.cat([seg_len.new_zeros(B, 1), seg_len.cumsum(1)], 1)
    return torch.stack([jepa3.composed_base(emb, act, cum[:, k], seg_len[:, k]) for k in range(3)], 1)


def level3_losses(jepa3, sigreg, emb, act, seg_len, a, history=3):
    h, c, latent = segment_states_and_actions(jepa3, emb, act, seg_len, a.d_max)          # (B, 4, D), (B, 3, D), (B, 3, 4)
    mode = getattr(a, "residual", "none")
    if mode in ("target", "cond"):
        base = residual_bases(jepa3, emb, act, seg_len, a)                                 # (B, 3, D)
        if mode == "cond": c = c + jepa3.comp_embed(base)
    pred = jepa3.predict(h[:, :history], c[:, :history])
    if mode == "target": pred = pred + base[:, :history]
    eps_pen = None
    if jepa3.factored:                                                                   # state + Delta(u, l) + eps, eps penalised
        eps = pred; pred = jepa3.factored_combine(h[:, :history], latent[:, :history], seg_len[:, :history], eps)
        eps_pen = (eps.float() ** 2).mean()
    reg = getattr(a, "reg", "sigreg")                                                    # Oct 31: anti-collapse regulariser ablation: sigreg (default) | vicreg | ema | none
    target = h
    if reg == "ema":                                                                     # BYOL / I-JEPA style: targets from a momentum copy of the encoder, stop-gradient, no regulariser
        with torch.no_grad():
            online = jepa3.encoder; jepa3.encoder = a._ema_enc
            try: target, _, _ = segment_states_and_actions(jepa3, emb, act, seg_len, a.d_max)
            finally: jepa3.encoder = online
    pred_loss = F.mse_loss(pred, target[:, 1 : history + 1].detach() if reg == "ema" else target[:, 1 : history + 1])
    if reg == "sigreg":
        sig = sigreg(h.flatten(2).transpose(0, 1)); reg_loss = a.sigreg_weight * sig
    else:
        with torch.no_grad(): sig = sigreg(h.flatten(2).transpose(0, 1))                 # logged for comparison, no gradient
        reg_loss = h.new_zeros(())
        if reg == "vicreg":                                                              # Bardes et al. 2022: variance hinge + off-diagonal covariance, weights 25/25/1 rescaled to invariance = 1
            x = h.reshape(-1, h.shape[-1]).float(); xc = x - x.mean(0)
            std = torch.sqrt(xc.var(0) + 1e-4); var_l = F.relu(1.0 - std).mean()
            cov = (xc.T @ xc) / (x.shape[0] - 1); off = cov - torch.diag(torch.diag(cov)); cov_l = (off ** 2).sum() / x.shape[1]
            reg_loss = a.vic_var * var_l + a.vic_cov * cov_l
    aux = {}
    if getattr(a, "idm_coeff", 0) > 0:                                                    # Oct 31: the authors' inverse-dynamics term (DROID idm_coeff 50): predict the macro-action from (h_t, h_t+1), target detached
        aux["idm"] = jepa3.idm_loss_fn(h[:, : history + 1], latent[:, :history])
    if getattr(a, "action_sigreg_coeff", 0) > 0:                                          # and their SIGReg on the macro-action latent (0.005)
        aux["act_sigreg"] = a._sig_act(latent[:, :history].transpose(0, 1))
    _c = jepa3.action_embed(latent); logits = jepa3.dur_head(torch.cat([h[:, :-1], _c], -1).reshape(-1, h.shape[-1] + _c.shape[-1]))   # planning-time input: no duration embedding (c leaks the true length)
    target = (seg_len - a.d_min).reshape(-1).clamp(0, logits.shape[-1] - 1)
    dur_loss = F.cross_entropy(logits, target); dur_acc = (logits.argmax(-1) == target).float().mean()
    loss = pred_loss + reg_loss + a.dur_loss_weight * dur_loss
    parts = dict(pred=pred_loss, sigreg=sig, dur=dur_loss, dur_acc=dur_acc)
    if "idm" in aux: loss = loss + a.idm_coeff * aux["idm"]; parts["idm"] = aux["idm"]
    if "act_sigreg" in aux: loss = loss + a.action_sigreg_coeff * aux["act_sigreg"]; parts["act_sig"] = aux["act_sigreg"]
    if eps_pen is not None:
        loss = loss + jepa3.factored_lambda * eps_pen; parts["eps"] = eps_pen
        with torch.no_grad(): parts["delta_share"] = (jepa3.action_effect(latent[:, :history], seg_len[:, :history]).float() ** 2).mean() / ((pred - h[:, :history]).float() ** 2).mean().clamp_min(1e-8)
    return loss, parts, latent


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


def set_explicit_queue(jepa3, model, a, n=4000):
    """Planner prior for the explicit lower-action mode: d_max lower-level macro-actions drawn from the lower level's queue, flattened."""
    if getattr(jepa3, "explicit_mode", None) is None: return
    q = model.get_level(a.level - 1).get_latent_action_queue()
    if q is None: return
    idx = torch.randint(q.shape[0], (n, a.d_max), device=q.device)
    jepa3.explicit_queue = q[idx].reshape(n, -1).detach().float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--mode", choices=["fixed", "fixed_phases", "rule", "split", "split_random", "random", "hmatch", "snap", "hdens"], required=True); ap.add_argument("--hist", default="1:0.34;2:0.33;3:0.33", help="random mode: length histogram (use ; between entries when passed through sbatch --export)")
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--d_min", type=int, default=None); ap.add_argument("--d_max", type=int, default=None)
    ap.add_argument("--target_mean", type=float, default=None); ap.add_argument("--quantile", type=float, default=0.75); ap.add_argument("--ema_decay", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--steps_per_epoch", type=int, default=71875); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sigreg_weight", type=float, default=None); ap.add_argument("--dur_loss_weight", type=float, default=0.1)
    ap.add_argument("--reg", choices=["sigreg", "vicreg", "ema", "none"], default="sigreg", help="Oct 31: anti-collapse regulariser of the trained level's state")
    ap.add_argument("--vic_var", type=float, default=1.0); ap.add_argument("--vic_cov", type=float, default=0.04); ap.add_argument("--ema_momentum", type=float, default=0.996)
    ap.add_argument("--idm_coeff", type=float, default=0.0, help="Oct 31: weight of the authors' inverse-dynamics term on (h_t, h_t+1) -> u_t (DROID config: 50); 0 = off (all earlier arms)")
    ap.add_argument("--action_sigreg_coeff", type=float, default=0.0, help="Oct 31: weight of SIGReg on the macro-action latent (DROID config: 0.005); 0 = off")
    ap.add_argument("--no_refresh", action="store_true")
    ap.add_argument("--rule_from_start", action="store_true"); ap.add_argument("--err_source", choices=["lower", "upper"], default="lower"); ap.add_argument("--upper_ckpt", default=None); ap.add_argument("--upper_cache", default=None); ap.add_argument("--upper_level", type=int, default=3)
    ap.add_argument("--pretrained", default=None); ap.add_argument("--cache", default=None); ap.add_argument("--val_cache", default=None)
    ap.add_argument("--config", default="ant_hjepa_l3"); ap.add_argument("--out_root", default=None); ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--level", type=int, default=3, help="the upper level to train on the cached stream of the level below (3: level-2 cache; 2: level-1 cache)")
    ap.add_argument("--residual", choices=["none", "target", "cond"], default="none", help="residual designs (Oct 26 Q12): the level composes the frozen level below through an explicit lower-action sequence; target = predict the residual on E(composed), cond = composed state enters the conditioning; none = standard (with --explicit_plan the control planned in the same action space)")
    ap.add_argument("--explicit_plan", action="store_true", help="configure the explicit lower-action planning mode without a residual (control)")
    ap.add_argument("--dense_lower", action="store_true", help="Nov 3 (step 3): the cache is a dense lifted level-2 stream at level-1 resolution; the trained level's segment lengths are in level-1 steps (the planner decomposes them into level-2 segments)")
    ap.add_argument("--subset_frac", type=float, default=None, help="Nov 8: train on a random fraction of the cached episodes (data-efficiency test); validation and the step budget are unchanged")
    ap.add_argument("--subset_seed", type=int, default=0, help="Nov 8: seed of the episode subset draw")
    ap.add_argument("--score_path", default=None, help="Nov 9 (UG-STR): per-episode dict of per-step standardised scores (refine_merge.py); replaces the density rule's error signal")
    ap.add_argument("--score_key", default="z_sens_rank", help="which score in --score_path drives the allocation (positive = shorter segments)")
    ap.add_argument("--score_shuffle_seed", type=int, default=None, help="shuffled control: permute the score values over steps with this seed")
    ap.add_argument("--no_calib", action="store_true", help="Nov 3: density rule without the histogram correction (the prior --hist shaped freely by uncertainty)")
    ap.add_argument("--beta", type=float, default=1.0, help="Nov 3: surprise strength of the histogram-matched rule (--mode hmatch, with --hist as the target)")
    ap.add_argument("--len_weight_gamma", type=float, default=None, help="Nov 2: one pass, three length options per start: loss = sum_d w_d L_d with w_d ~ gamma^(d-1), d = d_min..d_max (use with --mode fixed --stride 1 so starts cover every step)")
    ap.add_argument("--factored_mode", default="full", choices=["full", "resid", "delta", "noskip"], help="Nov 1 controls: resid = state + eps (no Delta), delta = state + Delta(u, l) (no eps), noskip = Delta(u, l) + eps (no identity skip)")
    ap.add_argument("--factored_lambda", type=float, default=None, help="stationary design (Oct 26 Q14): next state = state + Delta(u, l) + eps with lam * mean(eps^2) penalised")
    ap.add_argument("--ckpt_every", type=int, default=5000, help="mid-epoch resume checkpoint every N steps (scheduler kills are hourly on some nodes)")
    ap.add_argument("--upper_init", choices=["none", "encoder", "all"], default="none", help="initialise the trained level from the pretrained checkpoint's same level: its encoder only, or every parameter whose shape matches (Oct 26 Q10 redo)")
    ap.add_argument("--freeze_upper_encoder", action="store_true", help="keep the trained level's encoder fixed (with --upper_init encoder|all: the authors' level-2 representation), training only the macro-action encoder, the duration modules and the predictor")
    a = ap.parse_args()
    home = os.environ["HJEPA_HOME"]
    a.pretrained = a.pretrained or f"{home}/ckpts/ant/ant_hjepa_l2/seed42/ant_hjepa_l2_object.ckpt"
    a.cache = a.cache or f"{home}/l3cache/train.pt"; a.val_cache = a.val_cache or f"{home}/l3cache/val.pt"
    if a.d_min is None: a.d_min = a.stride
    if a.d_max is None: a.d_max = a.stride
    run_dir = os.path.join(a.out_root or f"{home}/ckpts/ant", a.name, f"seed{a.seed}"); os.makedirs(os.path.join(run_dir, "segments"), exist_ok=True)
    _ts = int(os.environ.get("TRAIN_SEED", a.seed))                                    # Oct 31: training-seed replication without moving the run directory (seed42/)
    torch.manual_seed(_ts); np.random.seed(_ts); dev = os.environ.get("TL_DEV", "cuda")
    if _ts != a.seed: print(f"training seed {_ts} (run directory seed{a.seed})", flush=True)

    # model: the official 3-level config with a segmented level 3; levels 1-2 copied from the pretrained 2-level model and frozen
    cfg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "train")
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        cfg = compose(config_name=a.config, overrides=[f"output_model_name={a.name}", f"seed={a.seed}"])
    OmegaConf.set_struct(cfg, False)
    Lv = cfg[f"level{a.level}"]
    Lv.segmentation = OmegaConf.create(dict(mode=a.mode, stride=a.stride, d_min=a.d_min, d_max=a.d_max, target_mean=a.target_mean,
                                            quantile=a.quantile, ema_decay=a.ema_decay, refresh=not a.no_refresh, dur_loss_weight=a.dur_loss_weight))
    Lv.action_encoder.max_chunk = max(int(Lv.action_encoder.max_chunk), a.d_max + 1)
    cfg.frozen_levels = list(range(1, a.level)); cfg.pretrained_base = a.pretrained; cfg.trainer.max_epochs = a.epochs
    if a.idm_coeff > 0 and not float(Lv.get("idm_coeff", 0) or 0):                       # Oct 31: build the IDM module for configs that lack it (Push-T, Cube, AntMaze)
        Lv.idm_coeff = a.idm_coeff; Lv.idm = OmegaConf.create({"hidden_dim": 256})
    if a.action_sigreg_coeff > 0 and not float(Lv.get("action_sigreg_coeff", 0) or 0): Lv.action_sigreg_coeff = a.action_sigreg_coeff
    if a.lr is None: a.lr = float(Lv.lr)
    if a.sigreg_weight is None: a.sigreg_weight = float(Lv.loss.embed.sigreg.weight)
    model, losses = create_world_model(cfg)
    base = torch.load(a.pretrained, map_location="cpu", weights_only=False)
    for L in range(1, a.level):
        if getattr(base.get_level(L), "factored_on_embed", False) or hasattr(base.get_level(L), "seg_d_max"): model.jepas[L - 1] = base.get_level(L)    # Nov 2/3: a factored or segmented lower level keeps its own module
        else: model.get_level(L).load_state_dict(base.get_level(L).state_dict())
        for p in model.get_level(L).parameters(): p.requires_grad_(False)
    model.normalizer_artifact = base.normalizer_artifact
    if a.upper_init != "none":                                   # same-level warm start from the pretrained checkpoint (shape-matched; the duration modules stay fresh)
        src = base.get_level(a.level).state_dict(); dst = model.get_level(a.level).state_dict()
        keep = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape and (a.upper_init == "all" or k.startswith("encoder."))}
        model.get_level(a.level).load_state_dict(keep, strict=False)
        print(f"upper_init={a.upper_init}: loaded {len(keep)}/{len(dst)} tensors of level {a.level} from the pretrained checkpoint; skipped (shape/absent): {sorted(k for k in src if k not in keep)[:8]}", flush=True)
    if a.freeze_upper_encoder:
        n = 0
        for p_ in model.get_level(a.level).encoder.parameters(): p_.requires_grad_(False); n += p_.numel()
        print(f"freeze_upper_encoder: level-{a.level} encoder frozen ({n} parameters)", flush=True)
    model.to(dev); model.eval(); jepa3 = model.get_level(a.level); jepa3.train(); sigreg = losses[f"sigreg_level{a.level}"].to(dev)
    if a.idm_coeff > 0:
        assert hasattr(jepa3, "idm_loss_fn"), "--idm_coeff needs a config with level idm_coeff > 0 (it builds the IDM module)"
        print(f"inverse-dynamics term on, weight {a.idm_coeff}", flush=True)
    if a.action_sigreg_coeff > 0:
        k = [k for k in losses if "action" in k and str(a.level) in k]; assert k, f"no action SIGReg module in {list(losses)}"
        a._sig_act = losses[k[0]].to(dev); print(f"action SIGReg on ({k[0]}), weight {a.action_sigreg_coeff}", flush=True)
    OmegaConf.save(cfg, os.path.join(run_dir, "config.yaml"))
    shutil.copy(os.path.join(os.path.dirname(a.pretrained), "normalizer.pt"), os.path.join(run_dir, "normalizer.pt"))

    cache = Cache(a.cache, dev); vcache = Cache(a.val_cache, dev)
    if a.subset_frac is not None:                                                        # Nov 8: episode subset; every pass (tables, rule errors, items) enumerates cache.eps
        n_all = len(cache.eps); keep = np.random.default_rng(a.subset_seed).choice(n_all, size=max(1, int(round(a.subset_frac * n_all))), replace=False)
        cache.eps = [cache.eps[i] for i in sorted(keep.tolist())]; print(f"subset: {len(cache.eps)} of {n_all} episodes (frac {a.subset_frac}, seed {a.subset_seed})", flush=True)
    span = 1 + 3 * a.d_max
    table = build_table(a, model if getattr(a, "rule_from_start", False) else None, cache)   # Nov 6: --rule_from_start applies the rule from epoch 1 (frozen lower levels make its errors available at the start)
    table.save(os.path.join(run_dir, "segments", "train_init.npz"))
    stats = table.stats(); stats["meta"] = table.meta
    json.dump(stats, open(os.path.join(run_dir, "segments", "stats_init.json"), "w"), indent=1)
    starts, lens = table_items(table, cache, span)
    if a.mode == "fixed_phases":                                                                  # Nov 5: items from every phase of the fixed grid
        parts = [table_items(BoundaryTable({e: np.arange(o, T, a.stride) for e, T in table.n_steps.items()}, table.n_steps), cache, span) for o in range(a.stride)]
        starts, lens = torch.cat([p_[0] for p_ in parts]), torch.cat([p_[1] for p_ in parts])
    print(f"{a.name}: mode {a.mode} d {a.d_min}..{a.d_max} stride {a.stride} | cache {len(cache.eps)} eps {cache.emb.shape} | initial table {stats} | "
          f"{len(starts)} training items | {a.epochs} x {a.steps_per_epoch} steps, batch {a.batch}, lr {a.lr}", flush=True)

    if a.residual != "none" or a.explicit_plan:
        jepa3.configure_explicit_lower_actions(model.get_level(a.level - 1), mode=a.residual, embed_dim=int(Lv.wm.embed_dim)); jepa3.to(dev)
        print(f"explicit lower-action mode: residual={a.residual}; planning action = {a.d_max} x {model.get_level(a.level - 1).action_encoder.output_dim} lower latents", flush=True)
    if a.dense_lower: jepa3.lower_dense = True                                                   # saved with the object; read by the planner
    if a.factored_lambda is not None:
        jepa3.configure_factored(int(Lv.action_encoder.output_dim), int(Lv.wm.embed_dim), a.factored_lambda); jepa3.to(dev)
        jepa3.factored_mode = a.factored_mode
        print(f"factored predictor: mode {a.factored_mode} (full = state + Delta(u, l) + eps), lambda {a.factored_lambda}", flush=True)
    if a.reg == "ema":
        import copy; a._ema_enc = copy.deepcopy(jepa3.encoder).eval()
        for p_ in a._ema_enc.parameters(): p_.requires_grad_(False)
        print(f"regulariser: EMA target encoder, momentum {a.ema_momentum}, no SIGReg", flush=True)
    elif a.reg != "sigreg": print(f"regulariser: {a.reg}" + (f" (var {a.vic_var}, cov {a.vic_cov})" if a.reg == "vicreg" else ""), flush=True)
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
        first_epoch, step = int(r["epoch"]), int(r["step"]); first_it = int(r.get("it", 0))
        if a.reg == "ema" and r.get("ema") is not None: a._ema_enc.load_state_dict(r["ema"])
        print(f"resumed at epoch {first_epoch} step-in-epoch {first_it} (global step {step}) from {resume_path}; {len(starts)} items", flush=True)
    else:
        first_it = 0
    for epoch in range(first_epoch, a.epochs):
        jepa3.train(); run = {}
        tpath_now = os.path.join(run_dir, "segments", f"table_ep{epoch}.npz")
        if not os.path.exists(tpath_now): table.save(tpath_now)                         # the table this epoch trains on, for mid-epoch resumes
        for it in range(first_it if epoch == first_epoch else 0, a.steps_per_epoch):
            sel = torch.randint(len(starts), (a.batch,), device=dev, generator=g)
            emb, act = cache.span(starts[sel], span)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if a.len_weight_gamma is not None:                                             # gamma-weighted loss over the length options
                    ds = list(range(a.d_min, a.d_max + 1)); w = torch.tensor([a.len_weight_gamma ** (d - a.d_min) for d in ds], device=dev); w = w / w.sum()
                    loss = 0.0; parts = {}; latent = None
                    for wd, d in zip(w, ds):
                        l_d, p_d, lat_d = level3_losses(jepa3, sigreg, emb, act, torch.full_like(lens[sel], d), a)
                        loss = loss + wd * l_d
                        for k, v in p_d.items(): parts[k] = parts.get(k, 0.0) + float(wd) * float(v)
                        parts[f"pred_d{d}"] = float(p_d["pred"])
                        if d == min(ds, key=lambda x: abs(x - 2)): latent = lat_d
                else:
                    loss, parts, latent = level3_losses(jepa3, sigreg, emb, act, lens[sel], a)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, float(cfg.trainer.gradient_clip_val)); opt.step(); sched.step(); step += 1
            if a.reg == "ema":
                with torch.no_grad():
                    for pe, po in zip(a._ema_enc.parameters(), jepa3.encoder.parameters()): pe.mul_(a.ema_momentum).add_(po.detach(), alpha=1 - a.ema_momentum)
            jepa3._update_latent_action_queue(latent.detach().float())
            for k, v in parts.items(): run[k] = run.get(k, 0.0) + float(v)
            if (it + 1) % a.log_every == 0:
                print(f"[Epoch {epoch}/{a.epochs}] step {it + 1}/{a.steps_per_epoch} " + " ".join(f"{k} {v / a.log_every:.4f}" for k, v in run.items()) +
                      f" lr {sched.get_last_lr()[0]:.2e} ({(time.time() - t0) / step * 1000:.0f} ms/step)", flush=True); run = {}
            if a.ckpt_every and (it + 1) % a.ckpt_every == 0 and (it + 1) < a.steps_per_epoch:
                torch.save({"jepa3": jepa3.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": g.get_state(), "table": tpath_now,
                            "epoch": epoch, "it": it + 1, "step": step, "ema": a._ema_enc.state_dict() if a.reg == "ema" else None}, resume_path + ".tmp"); os.replace(resume_path + ".tmp", resume_path)
        jepa3.eval(); val = validate(jepa3, sigreg, vcache, a, span)
        print(f"epoch {epoch + 1}: val " + " ".join(f"{k} {v:.4f}" for k, v in val.items()), flush=True)
        json.dump(val, open(os.path.join(run_dir, "segments", f"val_ep{epoch + 1}.json"), "w"))
        set_explicit_queue(jepa3, model, a); torch.save(model, os.path.join(run_dir, f"{a.name}_epoch_{epoch + 1}_object.ckpt"))
        if a.mode in ("rule", "split", "split_random", "random", "hmatch", "snap", "hdens") and not a.no_refresh and epoch + 1 < a.epochs:
            table = build_table(a, model, cache, prev=table); starts, lens = table_items(table, cache, span)
            table.save(os.path.join(run_dir, "segments", f"train_ep{epoch + 1}.npz")); stats = table.stats(); stats["meta"] = table.meta
            json.dump(stats, open(os.path.join(run_dir, "segments", f"stats_ep{epoch + 1}.json"), "w"), indent=1)
            print(f"segment refresh after epoch {epoch + 1}: {stats}; {len(starts)} items", flush=True)
        tpath = os.path.join(run_dir, "segments", f"table_after_ep{epoch + 1}.npz"); table.save(tpath)
        torch.save({"jepa3": jepa3.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": g.get_state(), "table": tpath,
                    "epoch": epoch + 1, "it": 0, "step": step, "ema": a._ema_enc.state_dict() if a.reg == "ema" else None}, resume_path + ".tmp"); os.replace(resume_path + ".tmp", resume_path)
    set_explicit_queue(jepa3, model, a)
    model.eval(); torch.save(model, os.path.join(run_dir, f"{a.name}_object.ckpt"))
    open(os.path.join(run_dir, "DONE"), "w").write(f"{time.ctime()} steps={step}\n")
    print(f"saved {run_dir}/{a.name}_object.ckpt ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
