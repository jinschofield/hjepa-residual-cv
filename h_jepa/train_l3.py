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
import math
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
    if a.mode == "score":                                        # Nov 20: waypoint scorer with a mean-length constraint (reach/scores.py files)
        from segmentation import score_boundaries
        if not hasattr(a, "_scores"): a._scores = {int(k): np.asarray(v) for k, v in torch.load(a.score_file, map_location="cpu", weights_only=False).items()}
        return score_boundaries(a._scores, n_steps, a.target_mean or 2.0, a.d_min, a.d_max)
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


def plan_loss(jepa3, emb, act, K, a):
    """Dec 1: full-horizon differentiable MPC.  From the first state of a real window the planner's own search (AdamW on the K macro-actions, box clip,
    cost = distance of the imagined end to the true state K segments ahead) makes a plan; its last --wp_unroll steps are differentiable.  The plan is then
    scored against the data: fh_end = it must END at the true end state (reach), fh_wp = its waypoints must be the true states on the way (realism),
    fh_act = its actions against the logged ones.  Segments have length 2, as at evaluation.  The model is reached through the rollout and through the solver."""
    n = emb.shape[0]; seg = torch.full((n, K), 2, dtype=torch.long, device=emb.device); S = a.wp_starts; U = int(a.wp_unroll); ar = torch.arange(n, device=emb.device)
    was = jepa3.training; jepa3.eval()                                              # the true states are encoded as the planner sees them: without dropout and with the running normalisation statistics (a small batch of windows has its own)
    with torch.no_grad(): h, _, latent = segment_states_and_actions(jepa3, emb, act, seg, a.d_max)
    hh = h.float(); ur = latent.float(); uu = ur.reshape(-1, ur.shape[-1]); lo, hi = uu.quantile(0.02, 0), uu.quantile(0.98, 0); L2 = torch.full((1, 1), 2, dtype=torch.long, device=emb.device)
    def roll(A, rep):
        cur = hh[:, 0].repeat_interleave(rep, 0); o = []; Lk = L2.expand(cur.shape[0], 1)
        for k in range(K):
            C = jepa3.action_embed(A[:, k : k + 1]) + jepa3.dur_embed((Lk.float() / jepa3.seg_d_max)[..., None]); P = jepa3.predict(cur[:, None], C)
            if jepa3.factored: P = jepa3.factored_combine(cur[:, None], A[:, k : k + 1], Lk, P)
            cur = P[:, 0].float(); o.append(cur)
        return torch.stack(o, 1)
    try:
        d0 = ((hh[:, 0] - hh[:, K]) ** 2).sum(-1); d0 = torch.maximum(d0, 0.25 * d0.median()); g = hh[:, K].repeat_interleave(S, 0); dS = d0.repeat_interleave(S, 0)
        with torch.enable_grad():
            A = (lo + (hi - lo) * torch.rand(n * S, K, uu.shape[-1], device=emb.device)).requires_grad_(True); opt = torch.optim.AdamW([A], lr=0.1)
            for _ in range(a.wp_inner - U):
                cc = (((roll(A, S)[:, -1] - g) ** 2).sum(-1) / dS).sum(); (gA,) = torch.autograd.grad(cc, A); A.grad = gA; opt.step()
                with torch.no_grad(): A.copy_(torch.minimum(torch.maximum(A, lo), hi))
        with torch.no_grad(): cc = (((roll(A, S)[:, -1] - g) ** 2).sum(-1) / dS).view(n, S); b = cc.argmin(1)
        Ab = A.detach().view(n, S, K, -1)[ar, b]
        if U > 0:
            v = opt.state[A]["exp_avg_sq"].view(n, S, K, -1)[ar, b]; pre = (v / (1 - 0.999 ** float(opt.state[A]["step"]))).sqrt() + 1e-8; mo = opt.state[A]["exp_avg"].view(v.shape[0], S, v.shape[1], -1)[torch.arange(v.shape[0], device=v.device), b]; t0 = float(opt.state[A]["step"]); Ab = Ab.clone().requires_grad_(True)
            try: import torch.nn.attention as _ta; ctx = _ta.sdpa_kernel(_ta.SDPBackend.MATH)
            except Exception: ctx = torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True)
            with torch.enable_grad(), ctx:
                for u_ in range(U):
                    c1 = (((roll(Ab, 1)[:, -1] - hh[:, K]) ** 2).sum(-1) / d0).sum(); (gA,) = torch.autograd.grad(c1, Ab, create_graph=True)
                    mo = 0.9 * mo + 0.1 * gA; Ab = torch.minimum(torch.maximum(Ab - 0.1 * (mo / (1 - 0.9 ** (t0 + u_ + 1))) / pre, lo), hi)
        W = roll(Ab, 1); mv = (hh[:, 1:] - hh[:, :-1]).norm(dim=-1); mv = torch.maximum(mv, 0.5 * mv.median())
        off = (W[:, : K - 1] - hh[:, 1:K]).norm(dim=-1) / mv[:, : K - 1]; end = ((W[:, -1] - hh[:, K]) ** 2).sum(-1) / d0
        return {"fh_wp": (off ** 2).mean(), "fh_end": end.mean(), "fh_act": (((Ab - ur) / (uu.std(0) + 1e-6)) ** 2).mean(), "fh_off": off.mean().detach(), "fh_left": end.detach().sqrt().mean()}
    finally: jepa3.train(was)


def compose_loss(jepa3, emb, act, m, P, a):
    """Dec 1: individual plans and their composition, without a long search.  A real window of P * m segments is cut into P pieces of m segments.
    The planner's own search plans each piece from its TRUE start state to its TRUE end state (a short search, which converges); its last --wp_unroll
    steps are differentiable.  ind_*: each plan alone must end at its piece's true end and pass through the true states (individual plans).
    cmp_*: the P plans are then run one after the other from the first state only, in imagination, and must still pass through the true states and
    end at the true end of the window (composition).  Segments have length 2, as at evaluation."""
    K = m * P; n = emb.shape[0]; dev = emb.device; S = a.wp_starts; U = int(a.wp_unroll); N = n * P; arN = torch.arange(N, device=dev)
    was = jepa3.training; jepa3.eval()                                              # as in plan_loss: the true states as the planner sees them
    with torch.no_grad(): h, _, latent = segment_states_and_actions(jepa3, emb, act, torch.full((n, K), 2, dtype=torch.long, device=dev), a.d_max)
    hh = h.float(); ur = latent.float(); uu = ur.reshape(-1, ur.shape[-1]); lo, hi = uu.quantile(0.02, 0), uu.quantile(0.98, 0); L2 = torch.full((1, 1), 2, dtype=torch.long, device=dev)
    def roll(start, A):
        cur = start; o = []; Lk = L2.expand(cur.shape[0], 1)
        for k in range(A.shape[1]):
            C = jepa3.action_embed(A[:, k : k + 1]) + jepa3.dur_embed((Lk.float() / jepa3.seg_d_max)[..., None]); Pn = jepa3.predict(cur[:, None], C)
            if jepa3.factored: Pn = jepa3.factored_combine(cur[:, None], A[:, k : k + 1], Lk, Pn)
            cur = Pn[:, 0].float(); o.append(cur)
        return torch.stack(o, 1)
    try:
        s0 = hh[:, 0:K:m].reshape(N, -1); g0 = hh[:, m::m].reshape(N, -1); d0 = ((s0 - g0) ** 2).sum(-1); d0 = torch.maximum(d0, 0.25 * d0.median())
        sS, gS, dS = s0.repeat_interleave(S, 0), g0.repeat_interleave(S, 0), d0.repeat_interleave(S, 0)
        with torch.enable_grad():
            A = (lo + (hi - lo) * torch.rand(N * S, m, uu.shape[-1], device=dev)).requires_grad_(True); opt = torch.optim.AdamW([A], lr=0.1)
            for _ in range(a.wp_inner - U):
                cc = (((roll(sS, A)[:, -1] - gS) ** 2).sum(-1) / dS).sum(); (gA,) = torch.autograd.grad(cc, A); A.grad = gA; opt.step()
                with torch.no_grad(): A.copy_(torch.minimum(torch.maximum(A, lo), hi))
        with torch.no_grad(): _c0 = (((roll(sS, A)[:, -1] - gS) ** 2).sum(-1) / dS).view(N, S); b = _c0.argmin(1); left0 = _c0.min(1).values.sqrt().mean()
        Ab = A.detach().view(N, S, m, -1)[arN, b]
        if U > 0:
            v = opt.state[A]["exp_avg_sq"].view(N, S, m, -1)[arN, b]; pre = (v / (1 - 0.999 ** float(opt.state[A]["step"]))).sqrt() + 1e-8; mo = opt.state[A]["exp_avg"].view(v.shape[0], S, v.shape[1], -1)[torch.arange(v.shape[0], device=v.device), b]; t0 = float(opt.state[A]["step"]); Ab = Ab.clone().requires_grad_(True)
            try: import torch.nn.attention as _ta; ctx = _ta.sdpa_kernel(_ta.SDPBackend.MATH)
            except Exception: ctx = torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True)
            with torch.enable_grad(), ctx:
                for u_ in range(U):
                    c1 = (((roll(s0, Ab)[:, -1] - g0) ** 2).sum(-1) / d0).sum(); (gA,) = torch.autograd.grad(c1, Ab, create_graph=True)
                    mo = 0.9 * mo + 0.1 * gA; Ab = torch.minimum(torch.maximum(Ab - 0.1 * (mo / (1 - 0.9 ** (t0 + u_ + 1))) / pre, lo), hi)
        mv = (hh[:, 1:] - hh[:, :-1]).norm(dim=-1); mv = torch.maximum(mv, 0.5 * mv.median()); tgt = hh[:, 1:].reshape(N, m, -1); mvp = mv.reshape(N, m)
        Wi = roll(s0, Ab); ind_end = ((Wi[:, -1] - g0) ** 2).sum(-1) / d0
        if os.environ.get("WP_DEBUG"): print(f"DBG compose windows: emb {tuple(emb.shape)} | start-to-end distance {float(d0.sqrt().mean()):.3f} | real move per segment {float(mv.mean()):.3f} | emb step-to-step change {float((emb[:, 1:] - emb[:, :-1]).norm(dim=-1).mean()):.3f} | emb norm {float(emb.norm(dim=-1).mean()):.3f} | left0 {float(left0):.3f}", flush=True)
        ind_wp = (((Wi[:, : m - 1] - tgt[:, : m - 1]).norm(dim=-1) / mvp[:, : m - 1]) ** 2).mean() if m > 1 else ind_end.sum() * 0
        Wc = roll(hh[:, 0], Ab.reshape(n, K, -1)); dK = ((hh[:, 0] - hh[:, K]) ** 2).sum(-1); dK = torch.maximum(dK, 0.25 * dK.median())
        off = (Wc[:, : K - 1] - hh[:, 1:K]).norm(dim=-1) / mv[:, : K - 1]; cmp_end = ((Wc[:, -1] - hh[:, K]) ** 2).sum(-1) / dK
        return {"ind_wp": ind_wp, "ind_end": ind_end.mean(), "cmp_wp": (off ** 2).mean(), "cmp_end": cmp_end.mean(), "ind_left0": left0, "ind_left": ind_end.detach().sqrt().mean(), "cmp_off": off.mean().detach(), "cmp_left": cmp_end.detach().sqrt().mean()}
    finally: jepa3.train(was)


def svreg_loss(z, n_dirs=256, generator=None):
    """Dec 17: sliced variance regularisation (Ren et al., arXiv 2611.35007, Eq. 1): E_u[max(0, 1 - std(z . u))^2], u uniform on the unit sphere.
    z (N, D): the estimation sample (all states of the batch, batch and time pooled).  One-sided: zero when every sampled direction has std >= 1."""
    z = z.float(); u = torch.randn(n_dirs, z.shape[-1], device=z.device, dtype=z.dtype, generator=generator); u = u / u.norm(dim=-1, keepdim=True)
    p = z @ u.T; std = torch.sqrt(p.var(0) + 1e-8)
    return (F.relu(1.0 - std) ** 2).mean()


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
    _awm_parts = None
    if (getattr(a, "awm_z", 0) > 0 or getattr(a, "awm_a", 0) > 0) and torch.is_grad_enabled():   # Dec 22: AWM (Agrawal et al. 2025, Alg. 3): the prediction term is trained on FGSM-perturbed (state, macro-action) inputs, see awm.py; off by default
        import awm as _awm; _awm_clean = pred_loss.detach(); pred_loss, _awm_parts = _awm.adversarial_pred_loss(jepa3, h, latent, seg_len, a, history, mode); _awm_parts["pred_clean"] = _awm_clean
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
    sv = None
    if getattr(a, "svreg_weight", 0) > 0:                                                 # Dec 17: SVReg on the trained level's state (added to the regulariser above; --sigreg_weight 0 or --reg none makes it the only one)
        sv = svreg_loss(h.reshape(-1, h.shape[-1]), getattr(a, "svreg_dirs", 256)); reg_loss = reg_loss + a.svreg_weight * sv
    aux = {}
    if getattr(a, "idm_coeff", 0) > 0:                                                    # Oct 31: the authors' inverse-dynamics term (DROID idm_coeff 50): predict the macro-action from (h_t, h_t+1), target detached
        aux["idm"] = jepa3.idm_loss_fn(h[:, : history + 1], latent[:, :history])
    if getattr(a, "emp_coeff", 0) > 0:                                                    # Nov 25: empowerment of IMAGINED transitions: recover the macro-action from (h_t, predicted h_t+1); target detached, gradient into the predictor
        _im = torch.stack([h[:, :history].reshape(-1, h.shape[-1]), pred.reshape(-1, pred.shape[-1])], 1)
        aux["emp"] = jepa3.idm_loss_fn(_im, latent[:, :history].reshape(-1, 1, latent.shape[-1]))
        if getattr(a, "hinge", 0):                                                       # Nov 27: adaptive form. Per state, the imagined pair must let the action be read back as well as the REAL pair of
            _idm = jepa3.idm_loss_fn.idm; _u = latent[:, :history].reshape(-1, latent.shape[-1]).detach()   # that same state does, and no better: the target is a feature of the environment, measured on real data
            _hs = h[:, :history].reshape(-1, h.shape[-1]); _hn = h[:, 1 : history + 1].reshape(-1, h.shape[-1])
            _er = ((_idm(_hs.detach(), _hn.detach()).float() - _u.float()) ** 2).mean(-1); _ei = ((_idm(_hs, pred.reshape(-1, pred.shape[-1])).float() - _u.float()) ** 2).mean(-1)
            aux["emp"] = F.relu(_ei - _er.detach()).mean() + _er.mean(); aux["rb_real"] = _er.mean().detach(); aux["rb_imag"] = _ei.mean().detach()   # the second term only trains the read-out on real pairs
    if getattr(a, "rb_real_coeff", 0) > 0:                                                # Nov 29: read-back on REAL pairs with the gradient INTO the action code (the authors' idm term detaches the code;
        _idm = jepa3.idm_loss_fn.idm; _u = latent[:, :history].reshape(-1, latent.shape[-1]).float()   # my Nov 25 term used imagined pairs).  Per code dimension: 1 - R^2 of the read-out from (state, true next state),
        _pr = _idm(h[:, :history].reshape(-1, h.shape[-1]).detach(), h[:, 1 : history + 1].reshape(-1, h.shape[-1]).detach()).float()   # scale-free, so shrinking the code does not lower it
        _r2 = 1.0 - ((_pr - _u) ** 2).mean(0) / _u.var(0).clamp_min(1e-8); aux["rb_real_loss"] = (1.0 - _r2).mean(); aux["rb_r2"] = _r2.mean().detach()
    a._wp_i = getattr(a, "_wp_i", 0) + 1
    if getattr(a, "wp_coeff", 0) > 0 and (a._wp_i % max(1, a.wp_every) == 0 or not torch.is_grad_enabled()):                                                     # Nov 29: waypoint realism.  A short search like the planner's (AdamW, box clip, terminal cost only) plans from the first
        _n = min(a.wp_states, h.shape[0]); _ix = torch.randperm(h.shape[0], device=h.device)[:_n]; _S = a.wp_starts; _K = history                # boundary state to the true state K segments ahead; the waypoints of the plan it
        _hh = h[_ix, : _K + 1].detach().float(); _ll = seg_len[_ix, :_K]                                                                        # prefers must lie on the true path.  The plan is found without gradient into the model;
        _uu = latent[:, :history].reshape(-1, latent.shape[-1]).detach().float(); _lo, _hi = _uu.quantile(0.02, 0), _uu.quantile(0.98, 0)       # the model is then trained so that this plan's waypoints are the true states.
        def _roll(_A, _rep):                                                                                                                    # _A (n * rep, K, L) -> imagined states (n * rep, K, D)
            _cur = _hh[:, 0].repeat_interleave(_rep, 0); _o = []
            for _k in range(_K):
                _Lk = _ll[:, _k].repeat_interleave(_rep, 0)[:, None]
                _C = jepa3.action_embed(_A[:, _k : _k + 1]) + jepa3.dur_embed((_Lk.float() / jepa3.seg_d_max)[..., None]); _P = jepa3.predict(_cur[:, None], _C)
                if jepa3.factored: _P = jepa3.factored_combine(_cur[:, None], _A[:, _k : _k + 1], _Lk, _P)
                _cur = _P[:, 0].float(); _o.append(_cur)
            return torch.stack(_o, 1)
        _U = int(getattr(a, "wp_unroll", 0)); assert _U < a.wp_inner
        _was = jepa3.training; jepa3.eval()                                              # without dropout, as the planner runs
        try:
            _g = _hh[:, _K].repeat_interleave(_S, 0); _d0 = ((_hh[:, 0] - _hh[:, _K]) ** 2).sum(-1); _d0 = torch.maximum(_d0, 0.25 * _d0.median()).repeat_interleave(_S, 0)
            with torch.enable_grad():
                _A = (_lo + (_hi - _lo) * torch.rand(_n * _S, _K, _uu.shape[-1], device=h.device)).requires_grad_(True); _opt = torch.optim.AdamW([_A], lr=0.1)
                for _ in range(a.wp_inner - _U):
                    _cc = (((_roll(_A, _S)[:, -1] - _g) ** 2).sum(-1) / _d0).sum(); (_gA,) = torch.autograd.grad(_cc, _A); _A.grad = _gA; _opt.step()
                    with torch.no_grad(): _A.copy_(torch.minimum(torch.maximum(_A, _lo), _hi))
            with torch.no_grad(): _cc = (((_roll(_A, _S)[:, -1] - _g) ** 2).sum(-1) / _d0).view(_n, _S); _b = _cc.argmin(1)
            _Ab = _A.detach().view(_n, _S, _K, -1)[torch.arange(_n, device=h.device), _b]
            if _U > 0:                                                                   # Dec 1: differentiable MPC. The LAST _U steps of the search are redone for the chosen start as differentiable steps
                _v = _opt.state[_A]["exp_avg_sq"].view(_n, _S, _K, -1)[torch.arange(_n, device=h.device), _b]; _pre = (_v / (1 - 0.999 ** float(_opt.state[_A]["step"]))).sqrt() + 1e-8; _mo = _opt.state[_A]["exp_avg"].view(_n, _S, _K, -1)[torch.arange(_n, device=h.device), _b]; _t0 = float(_opt.state[_A]["step"])   # (the search's own per-number step scale, held fixed),
                _g1 = _hh[:, _K]; _d1 = _d0.view(_n, _S)[:, 0]; _Ab = _Ab.clone().requires_grad_(True)                                   # so the plan is a function of the model and the loss below
                try: import torch.nn.attention as _ta; _ctx = _ta.sdpa_kernel(_ta.SDPBackend.MATH)                                       # the fused attention kernels have no second derivative
                except Exception: _ctx = torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True)
                with torch.enable_grad(), _ctx:                                                                                          # reaches the model through the solver as well as the rollout.
                    for _u in range(_U):
                        _c1 = (((_roll(_Ab, 1)[:, -1] - _g1) ** 2).sum(-1) / _d1).sum(); (_gA,) = torch.autograd.grad(_c1, _Ab, create_graph=True)
                        _mo = 0.9 * _mo + 0.1 * _gA; _Ab = torch.minimum(torch.maximum(_Ab - 0.1 * (_mo / (1 - 0.9 ** (_t0 + _u + 1))) / _pre, _lo), _hi)   # the search's own Adam step, with its momentum; differentiable in the new gradient
                _sdu = _uu.std(0) + 1e-6; aux["wp_act"] = (((_Ab - latent[_ix, :_K].detach().float()) / _sdu) ** 2).mean()               # imitation through the solver: the plan against the logged actions
            _W = _roll(_Ab, 1); _mv = (_hh[:, 1:_K] - _hh[:, : _K - 1]).norm(dim=-1); _mv = torch.maximum(_mv, 0.5 * _mv.median())                       # floor: a state that barely moves must not blow up the ratio                                            # gradient into the model here only
            _off = (_W[:, : _K - 1] - _hh[:, 1:_K]).norm(dim=-1) / _mv
            aux["wp"] = (_off ** 2).mean(); aux["wp_off"] = _off.mean().detach(); aux["wp_cost"] = _cc.min(1).values.sqrt().mean().detach(); aux["wp_cost1"] = (((_W[:, -1] - _hh[:, _K]) ** 2).sum(-1) / _d0.view(_n, _S)[:, 0]).sqrt().mean().detach()
            if os.environ.get("WP_DEBUG"):                                               # Dec 1 debug: the composition code's search on the very same windows and states
                _dbg = compose_loss(jepa3, emb[_ix], act[_ix], _K, 1, a); aux["dbg_left0"] = _dbg["ind_left0"]; aux["dbg_off"] = _dbg["cmp_off"]
                print(f"DBG trainer windows: emb {tuple(emb.shape)} | start-to-end distance {float(_d0.view(_n, _S)[:, 0].sqrt().mean()):.3f} | real move per segment {float(_mv.mean()):.3f} | emb step-to-step change {float((emb[:, 1:] - emb[:, :-1]).norm(dim=-1).mean()):.3f} | emb norm {float(emb.norm(dim=-1).mean()):.3f}", flush=True)
                _h2 = segment_states_and_actions(jepa3, emb[_ix], act[_ix], seg_len[_ix], a.d_max)[0].float(); aux["dbg_hgap"] = ((_h2 - _hh).norm(dim=-1).mean() / _mv.mean()).detach()
        finally: jepa3.train(_was)
    if getattr(a, "inert_coeff", 0) > 0:                                                  # Nov 25: inertness outside the trained range: macro-actions pushed to 2-4x their spread about the batch mean must predict (almost) no move
        _u = latent[:, :history].detach(); _mu = _u.reshape(-1, _u.shape[-1]).mean(0)
        _k = a.inert_lo + (a.inert_hi - a.inert_lo) * torch.rand(_u.shape[0], _u.shape[1], 1, device=_u.device, dtype=_u.dtype)
        _uo = _mu + _k * (_u - _mu); _co = jepa3.action_embed(_uo) + jepa3.dur_embed((seg_len[:, :history].to(_uo.dtype) / jepa3.seg_d_max)[..., None])
        _po = jepa3.predict(h[:, :history], _co)
        if jepa3.factored: _po = jepa3.factored_combine(h[:, :history], _uo, seg_len[:, :history], _po)
        _real = ((h[:, 1 : history + 1] - h[:, :history]).float() ** 2).sum(-1).mean().detach().clamp_min(1e-8)
        aux["inert"] = ((_po - h[:, :history].detach()).float() ** 2).sum(-1).mean() / _real      # imagined out-of-range move relative to a real move
        if getattr(a, "hinge", 0): aux["inert"] = F.relu(((_po - h[:, :history].detach()).float() ** 2).sum(-1) / _real - a.inert_tol).mean()   # tolerated up to inert_tol of a real move
    if getattr(a, "overlap_coeff", 0) > 0:                                                # Nov 27: overlap between the raw action dimensions, penalised directly: the moves that the 4 dimensions
        _hs = h[:, :history].reshape(-1, h.shape[-1]).detach(); _us = latent[:, :history].reshape(-1, latent.shape[-1]).detach(); _ls = seg_len[:, :history].reshape(-1)   # cause (columns of d next-state / d action) should not be parallel
        _n = min(64, _hs.shape[0]); _ix = torch.randperm(_hs.shape[0], device=_hs.device)[:_n]; _H0 = _hs[_ix][:, None]; _U0 = _us[_ix]; _L0 = _ls[_ix][:, None]
        _sd = _us.std(0).clamp_min(1e-6); _dl = 0.1 * _sd
        def _fwd(_U):
            _C = jepa3.action_embed(_U[:, None]) + jepa3.dur_embed((_L0.to(_U.dtype) / jepa3.seg_d_max)[..., None]); _P = jepa3.predict(_H0, _C)
            if jepa3.factored: _P = jepa3.factored_combine(_H0, _U[:, None], _L0, _P)
            return _P[:, 0].float()
        _was = jepa3.training; jepa3.eval()                                              # Nov 29 fix: the predictor has dropout 0.1; with dropout on, each pass draws its own mask and the finite
        try:                                                                             # differences were dominated by dropout noise (training overlap 0.003 against 0.62 without dropout)
            _b0 = _fwd(_U0); _cols = []
            for _d in range(_U0.shape[-1]):
                _e = torch.zeros_like(_U0); _e[:, _d] = _dl[_d]; _cols.append(_fwd(_U0 + _e) - _b0)
        finally: jepa3.train(_was)
        _J = torch.stack(_cols, -1); _Jn = _J / _J.norm(dim=1, keepdim=True).clamp_min(1e-8); _G = _Jn.transpose(1, 2) @ _Jn          # (n, L, L) cosines between the moves
        _off = _G - torch.diag_embed(torch.diagonal(_G, dim1=1, dim2=2)); aux["overlap"] = ((F.relu(_off ** 2 - a.overlap_tol) if getattr(a, "hinge", 0) else _off ** 2).sum((1, 2)).mean() - (a.overlap_tol * 0 if not getattr(a, "hinge", 0) else 0)) / (_G.shape[-1] * (_G.shape[-1] - 1))   # mean squared cosine over the pairs
    if getattr(a, "action_sigreg_coeff", 0) > 0:                                          # and their SIGReg on the macro-action latent (0.005)
        aux["act_sigreg"] = a._sig_act(latent[:, :history].transpose(0, 1))
    _c = jepa3.action_embed(latent); logits = jepa3.dur_head(torch.cat([h[:, :-1], _c], -1).reshape(-1, h.shape[-1] + _c.shape[-1]))   # planning-time input: no duration embedding (c leaks the true length)
    target = (seg_len - a.d_min).reshape(-1).clamp(0, logits.shape[-1] - 1)
    dur_loss = F.cross_entropy(logits, target); dur_acc = (logits.argmax(-1) == target).float().mean()
    loss = pred_loss + reg_loss + a.dur_loss_weight * dur_loss
    parts = dict(pred=pred_loss, sigreg=sig, dur=dur_loss, dur_acc=dur_acc)
    if getattr(jepa3, "skill_vae", None) is not None and "rec" in jepa3.skill_vae.last:   # Dec 22 Skill-JEPA baseline (skillvae.py): L_rec + beta * L_KL on the segments of this call
        _sk = jepa3.skill_vae.last; loss = loss + _sk["rec"] + jepa3.skill_vae.beta * _sk["kl"]; parts["rec"] = _sk["rec"]; parts["kl"] = _sk["kl"]
    if _awm_parts is not None: parts.update(_awm_parts)                                    # Dec 22: AWM log values ("pred" is then the adversarial prediction loss, "pred_clean" the unperturbed one)
    if sv is not None: parts["svreg"] = sv
    if getattr(a, "ppe_weight", 0) > 0:                                                   # Nov 15: predicted-performance-error head: log of the squared error at each segment end, from (state, conditioning)
        e_t = ((pred.float() - h[:, 1 : history + 1].float()) ** 2).sum(-1).detach()
        ppe_log = jepa3.ppe(h[:, :history], c[:, :history]).float()
        ppe_loss = F.smooth_l1_loss(ppe_log, torch.log(e_t + 1e-6)); loss = loss + a.ppe_weight * ppe_loss
        parts["ppe"] = ppe_loss
        with torch.no_grad(): parts["ppe_corr"] = torch.corrcoef(torch.stack([ppe_log.reshape(-1), torch.log(e_t + 1e-6).reshape(-1)]))[0, 1]
    if "idm" in aux: loss = loss + a.idm_coeff * aux["idm"]; parts["idm"] = aux["idm"]
    _sch = 1.0
    if getattr(a, "reg_decay", 1.0) < 1.0:                                                # Nov 27: the three terms are strong while the action code forms and fade to reg_decay of their weight
        _sch = a.reg_decay + (1.0 - a.reg_decay) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(getattr(a, "_progress", 0.0)))))
    if "emp" in aux:
        _g = 1.0
        if getattr(a, "emp_rule_share", 0) > 0:                                           # Nov 27: weight the empowerment term by the rule from the across-model fit: the larger the share of the
            with torch.no_grad():                                                         # imagined state change that the action sets alone, the smaller the weight; zero at emp_rule_share
                _hs = h[:, :history].reshape(-1, h.shape[-1]); _us = latent[:, :history].reshape(-1, latent.shape[-1]); _ls = seg_len[:, :history].reshape(-1)
                _S = min(48, _hs.shape[0]); _A = min(96, _us.shape[0]); _ps = torch.randperm(_hs.shape[0], device=_hs.device)[:_S]; _pa = torch.randperm(_us.shape[0], device=_us.device)[:_A]
                _H = _hs[_ps][:, None].expand(_S, _A, -1).reshape(-1, 1, _hs.shape[-1]); _U = _us[_pa][None].expand(_S, _A, -1).reshape(-1, 1, _us.shape[-1]); _L = _ls[_pa][None].expand(_S, _A).reshape(-1, 1)
                _was2 = jepa3.training; jepa3.eval()                                     # Nov 29: measured without dropout, as the offline measurement is
                _C = jepa3.action_embed(_U) + jepa3.dur_embed((_L.to(_U.dtype) / jepa3.seg_d_max)[..., None]); _P = jepa3.predict(_H, _C); jepa3.train(_was2)
                if jepa3.factored: _P = jepa3.factored_combine(_H, _U, _L, _P)
                _CH = (_P - _H).float().reshape(_S, _A, -1); _gm = _CH.mean((0, 1), keepdim=True); _am = _CH.mean(0, keepdim=True) - _gm
                _share = ((_am ** 2).sum() * _S / ((_CH - _gm) ** 2).sum().clamp_min(1e-12)).clamp(0, 1)
                a._share_ema = _share if getattr(a, "_share_ema", None) is None else 0.98 * a._share_ema + 0.02 * _share
                _g = (1.0 - a._share_ema / a.emp_rule_share).clamp(0, 1)
            parts["act_share"] = a._share_ema; parts["emp_gate"] = _g
        loss = loss + a.emp_coeff * _g * _sch * aux["emp"]; parts["emp"] = aux["emp"]
        if "rb_real" in aux: parts["rb_real"] = aux["rb_real"]; parts["rb_imag"] = aux["rb_imag"]
    if "rb_real_loss" in aux: loss = loss + a.rb_real_coeff * _sch * aux["rb_real_loss"]; parts["rbreal"] = aux["rb_real_loss"]; parts["rb_r2"] = aux["rb_r2"]
    if "wp" in aux: loss = loss + a.wp_coeff * max(1, a.wp_every) * _sch * aux["wp"]; parts["wp"] = aux["wp"]; parts["wp_off"] = aux["wp_off"]; parts["wp_cost"] = aux["wp_cost"]; parts["wp_cost1"] = aux["wp_cost1"]
    for _k in ("dbg_left0", "dbg_off", "dbg_hgap"):
        if _k in aux: parts[_k] = aux[_k]
    if "wp_act" in aux: loss = loss + getattr(a, "wp_act_coeff", 0.0) * max(1, a.wp_every) * _sch * aux["wp_act"]; parts["wp_act"] = aux["wp_act"]
    if "inert" in aux: loss = loss + a.inert_coeff * _sch * aux["inert"]; parts["inert"] = aux["inert"]
    if "overlap" in aux: loss = loss + a.overlap_coeff * _sch * aux["overlap"]; parts["overlap"] = aux["overlap"]
    if "act_sigreg" in aux: loss = loss + a.action_sigreg_coeff * aux["act_sigreg"]; parts["act_sig"] = aux["act_sigreg"]
    if eps_pen is not None:
        loss = loss + jepa3.factored_lambda * eps_pen; parts["eps"] = eps_pen
        with torch.no_grad(): parts["delta_share"] = (jepa3.action_effect(latent[:, :history], seg_len[:, :history]).float() ** 2).mean() / ((pred - h[:, :history]).float() ** 2).mean().clamp_min(1e-8)
    return loss, parts, latent


def tdist_pairs(cache, n, gen, kmin=1, kmax=0):
    """Dec 13 (--tdist_weight): n positive pairs (flat index of s_t, flat index of s_{t+k}, k) from the SAME cached trajectory.
    k (lower-level steps) is drawn log-uniformly in [kmin, min(kmax, T-1)] (kmax 0 = the whole trajectory), t uniformly where t + k fits."""
    dev = cache.device
    if getattr(cache, "_td_n", None) != len(cache.eps):
        cache._td_off = torch.tensor([cache.off[e] for e in cache.eps], device=dev, dtype=torch.long)
        cache._td_T = torch.tensor([cache.T2[e] for e in cache.eps], device=dev, dtype=torch.long); cache._td_n = len(cache.eps)
    ix = torch.randint(len(cache.eps), (n,), device=dev, generator=gen); off, T = cache._td_off[ix], cache._td_T[ix]
    hi = (T - 1).clamp_min(1)
    if kmax and kmax > 0: hi = hi.clamp(max=int(kmax))
    lo = torch.full_like(hi, int(kmin)).minimum(hi)
    u = torch.rand(n, device=dev, generator=gen)
    k = torch.exp(torch.log(lo.float()) + u * (torch.log(hi.float() + 1.0) - torch.log(lo.float()))).floor().long().minimum(hi).maximum(lo)
    t = (torch.rand(n, device=dev, generator=gen) * (T - k).float()).floor().long().clamp(min=0)
    return off + t, off + t + k, k


def _tdist_d(jepa3, cache, i0, i1):
    x = torch.stack([cache.emb[i0], cache.emb[i1]], 1).float()                                   # (n, 2, D_lower)
    h = jepa3.encoder.encode_info({"x": x}, key="x")["embed"].view(x.shape[0], 2, -1).float()
    return (h[:, 0] - h[:, 1]).norm(dim=-1)


def _spearman(x, y):
    rx = torch.argsort(torch.argsort(x + 1e-6 * torch.rand_like(x))).float(); ry = torch.argsort(torch.argsort(y + 1e-6 * torch.rand_like(y))).float()
    return torch.corrcoef(torch.stack([rx, ry]))[0, 1]


def tdist_loss(jepa3, cache, a, gen):
    """Dec 13: long-range temporal-distance term, positive pairs only.  The planner's goal cost is the squared L2 distance between
    level states (JEPA.criterion, MSE), so its ordering is that of d = ||E(s_t) - E(s_{t+k})||.  The term makes log d affine in log k with
    slope 1 (d proportional to the number of steps between the two states on the trajectory):
        r = log d - log k - log s,   log s = batch mean of (log d - log k)   (the closed-form least-squares scale, so no scale parameter
        has to be learned at the trainer's 1e-5 learning rate; the global scale is left to SIGReg),   loss = Huber_delta(r).
    No negatives and no random pairs: both states of every pair come from one trajectory.  Returns (loss, stats)."""
    i0, i1, k = tdist_pairs(cache, a.tdist_pairs, gen, a.tdist_kmin, a.tdist_kmax)
    d = _tdist_d(jepa3, cache, i0, i1)
    ld = torch.log(d + 1e-4); lk = torch.log(k.float()); log_s = (ld - lk).mean()
    r = ld - lk - log_s
    loss = F.huber_loss(r, torch.zeros_like(r), delta=a.tdist_delta)
    with torch.no_grad(): st = {"td_loss": loss.detach(), "td_logs": log_s.detach(), "td_spear": _spearman(k.float(), d.detach()), "td_rstd": r.std().detach()}
    return loss, st


@torch.no_grad()
def tdist_geometry(jepa3, cache, a, n=20000, seed=0):
    """Validation read-out of the term's target: median d(k) / d(k >= 32) for k = 2, 4, 8 lower steps, Spearman(d, k), and the term itself."""
    g = torch.Generator(device=cache.device); g.manual_seed(seed); out = {}
    i0, i1, k = tdist_pairs(cache, n, g, 1, 0)
    d = torch.cat([_tdist_d(jepa3, cache, i0[s : s + 4096], i1[s : s + 4096]) for s in range(0, n, 4096)])
    out["tdv_spear"] = float(_spearman(k.float(), d))
    r = torch.log(d + 1e-4) - torch.log(k.float()); r = r - r.mean(); out["tdv_loss"] = float(F.huber_loss(r, torch.zeros_like(r), delta=getattr(a, "tdist_delta", 0.5)))
    far = d[k >= 32].median() if (k >= 32).any() else d[k == k.max()].median()
    for kk in (2, 4, 8, 16):
        sel = k == kk
        if sel.any(): out[f"tdv_ratio_k{kk}"] = float(d[sel].median() / far)
    return out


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
    out = {k: v / n for k, v in tot.items()}
    if getattr(a, "tdist_weight", 0) > 0 or os.environ.get("TDIST_VAL"):                        # Dec 13: the temporal-distance term's target on validation data
        out.update(tdist_geometry(jepa3, cache, a))
    return out


def set_explicit_queue(jepa3, model, a, n=4000):
    """Planner prior for the explicit lower-action mode: d_max lower-level macro-actions drawn from the lower level's queue, flattened."""
    if getattr(jepa3, "explicit_mode", None) is None: return
    q = model.get_level(a.level - 1).get_latent_action_queue()
    if q is None: return
    idx = torch.randint(q.shape[0], (n, a.d_max), device=q.device)
    jepa3.explicit_queue = q[idx].reshape(n, -1).detach().float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--mode", choices=["fixed", "fixed_phases", "rule", "split", "split_random", "random", "hmatch", "snap", "hdens", "score"], required=True); ap.add_argument("--hist", default="1:0.34;2:0.33;3:0.33", help="random mode: length histogram (use ; between entries when passed through sbatch --export)")
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--d_min", type=int, default=None); ap.add_argument("--d_max", type=int, default=None)
    ap.add_argument("--target_mean", type=float, default=None); ap.add_argument("--quantile", type=float, default=0.75); ap.add_argument("--ema_decay", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--steps_per_epoch", type=int, default=71875); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sigreg_weight", type=float, default=None); ap.add_argument("--dur_loss_weight", type=float, default=0.1); ap.add_argument("--no_dur_input", action="store_true", help="Dec 6 ablation: replace the length input with a constant")
    ap.add_argument("--score_file", default=None, help="Nov 20: per-step waypoint scores {episode: (T,)} for --mode score")
    ap.add_argument("--ppe_weight", type=float, default=0.0, help="Nov 15: weight of the predicted-performance-error head's loss (0 = no head)"); ap.add_argument("--ppe_detach", action="store_true", help="the head's gradient does not reach the encoder/predictor")
    ap.add_argument("--reg", choices=["sigreg", "vicreg", "ema", "none"], default="sigreg", help="Oct 31: anti-collapse regulariser of the trained level's state")
    ap.add_argument("--vic_var", type=float, default=1.0); ap.add_argument("--vic_cov", type=float, default=0.04); ap.add_argument("--ema_momentum", type=float, default=0.996)
    ap.add_argument("--inert_coeff", type=float, default=0.0, help="Nov 25: weight of the inertness term: for macro-actions scaled to inert_lo..inert_hi times their spread, the squared predicted move relative to a real move; 0 = off")
    ap.add_argument("--inert_lo", type=float, default=2.0); ap.add_argument("--inert_hi", type=float, default=4.0)
    ap.add_argument("--hinge", type=int, default=0, help="Nov 27: 1 = adaptive terms: read-back is pushed per state only up to the read-back of the real pair of that state; overlap and the invented move only above their tolerances")
    ap.add_argument("--overlap_tol", type=float, default=0.1); ap.add_argument("--inert_tol", type=float, default=0.25)
    ap.add_argument("--reg_decay", type=float, default=1.0, help="Nov 27: < 1 fades the three terms over training (cosine) to this fraction of their weight")
    ap.add_argument("--overlap_coeff", type=float, default=0.0, help="Nov 27: weight of the overlap penalty: the mean squared cosine between the moves of the imagined next state that the raw action dimensions cause (finite differences of 0.1 sd, 64 states per batch); 0 = off")
    ap.add_argument("--emp_rule_share", type=float, default=0.0, help="Nov 27: > 0 scales the empowerment term by 1 - (action-alone share of the imagined state change) / this value, clipped to 0..1; the share is measured on each batch (48 states x 96 actions, running mean). 0 = constant weight")
    ap.add_argument("--rb_real_coeff", type=float, default=0.0, help="Nov 29: read-back of the action code from REAL (state, next state) pairs, gradient into the code; loss = mean over code dimensions of 1 - R^2")
    ap.add_argument("--wp_coeff", type=float, default=0.0, help="Nov 29: waypoint realism: the waypoints of the plan a short search prefers must be the true states (squared relative distance)")
    ap.add_argument("--cmp_P", type=int, default=0, help="Dec 1: individual plans and their composition: P pieces (0 = off) of --cmp_m segments each; each piece gets its own short search, then the P plans are run in a row from the first state")
    ap.add_argument("--cmp_m", type=int, default=3); ap.add_argument("--cmp_every", type=int, default=8); ap.add_argument("--cmp_states", type=int, default=16)
    ap.add_argument("--cmp_coeff", type=float, default=0.1, help="weight of the composition term"); ap.add_argument("--cmp_ind_coeff", type=float, default=1.0, help="the individual-plan terms, relative to --cmp_coeff")
    ap.add_argument("--fh_K", type=int, default=0, help="Dec 1: full-horizon differentiable MPC: plans of K segments (the planner's horizon at evaluation) from the start to the end of a real window; 0 = off")
    ap.add_argument("--fh_every", type=int, default=8); ap.add_argument("--fh_states", type=int, default=16); ap.add_argument("--fh_coeff", type=float, default=0.1, help="weight of the waypoint term of the full-horizon plan")
    ap.add_argument("--fh_end_coeff", type=float, default=1.0, help="the end term (the plan must end at the true end state), relative to --fh_coeff"); ap.add_argument("--fh_act_coeff", type=float, default=0.0, help="the logged-action term, relative to --fh_coeff")
    ap.add_argument("--wp_unroll", type=int, default=0, help="Dec 1: differentiable MPC: the last N steps of the waypoint search are differentiable, so the waypoint (and action) loss reaches the model through the solver; 0 = the plan is a constant")
    ap.add_argument("--wp_act_coeff", type=float, default=0.0, help="Dec 1: with --wp_unroll: weight of the imitation term, the solver's plan against the logged macro-actions (in their spread)")
    ap.add_argument("--wp_states", type=int, default=48); ap.add_argument("--wp_starts", type=int, default=4); ap.add_argument("--wp_inner", type=int, default=12); ap.add_argument("--wp_every", type=int, default=4)
    ap.add_argument("--emp_coeff", type=float, default=0.0, help="Nov 25: weight of the empowerment term on imagined transitions: the inverse model must recover the macro-action from (state, PREDICTED next state); 0 = off")
    ap.add_argument("--skill_vae_beta", type=float, default=None, help="Dec 22: Skill-JEPA baseline (Coddou et al. 2026): the top-level action becomes a conditional VAE skill with prior N(0, I); the value is the KL weight (paper: 0.01); unset = off")
    ap.add_argument("--idm_coeff", type=float, default=0.0, help="Oct 31: weight of the authors' inverse-dynamics term on (h_t, h_t+1) -> u_t (DROID config: 50); 0 = off (all earlier arms)")
    ap.add_argument("--awm_z", type=float, default=0.0, help="Dec 22: AWM (awm.py; Agrawal et al. 2025): radius of the adversarial perturbation of the top-level state input, in units of the std of the first minibatch; 0 = off"); ap.add_argument("--awm_a", type=float, default=0.0, help="Dec 22: AWM: the same for the latent macro-action")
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
    ap.add_argument("--const_lr", action="store_true", help="Dec 22: keep the learning rate constant at --lr (no cosine decay); used by the AWM fine-tune, as the official AWM code has no scheduler")
    ap.add_argument("--init_from", default=None, help="Nov 13: start from the weights of this object checkpoint (e.g. an epoch checkpoint) instead of fresh")
    ap.add_argument("--start_epoch", type=int, default=None, help="Nov 13: begin at this epoch index (the schedule is advanced accordingly); with --init_from this replaces the later epochs")
    ap.add_argument("--start_score", default=None, help="Nov 13: per-episode dict of per-step scores (diag_cmi.py format); training windows are sampled with weight exp(+-z/temp) of the score at their start step")
    ap.add_argument("--start_key", default="cmi"); ap.add_argument("--start_temp", type=float, default=1.0)
    ap.add_argument("--start_invert", action="store_true", help="low score -> high sampling weight (target the LOW-conditional-MI starts)")
    ap.add_argument("--start_jitter", type=int, default=0, help="perturb each sampled window start by up to +-J lower-level steps inside its episode")
    ap.add_argument("--no_calib", action="store_true", help="Nov 3: density rule without the histogram correction (the prior --hist shaped freely by uncertainty)")
    ap.add_argument("--beta", type=float, default=1.0, help="Nov 3: surprise strength of the histogram-matched rule (--mode hmatch, with --hist as the target)")
    ap.add_argument("--len_weight_gamma", type=float, default=None, help="Nov 2: one pass, three length options per start: loss = sum_d w_d L_d with w_d ~ gamma^(d-1), d = d_min..d_max (use with --mode fixed --stride 1 so starts cover every step)")
    ap.add_argument("--factored_mode", default="full", choices=["full", "resid", "delta", "noskip"], help="Nov 1 controls: resid = state + eps (no Delta), delta = state + Delta(u, l) (no eps), noskip = Delta(u, l) + eps (no identity skip)")
    ap.add_argument("--factored_lambda", type=float, default=None, help="stationary design (Oct 26 Q14): next state = state + Delta(u, l) + eps with lam * mean(eps^2) penalised")
    ap.add_argument("--ckpt_every", type=int, default=5000, help="mid-epoch resume checkpoint every N steps (scheduler kills are hourly on some nodes)")
    ap.add_argument("--upper_init", choices=["none", "encoder", "all"], default="none", help="initialise the trained level from the pretrained checkpoint's same level: its encoder only, or every parameter whose shape matches (Oct 26 Q10 redo)")
    ap.add_argument("--tdist_weight", type=float, default=0.0, help="Dec 13: weight of the long-range temporal-distance term (positive pairs from one trajectory; log ||E(s_t)-E(s_t+k)|| affine in log k, slope 1, Huber); 0 = off")
    ap.add_argument("--tdist_pairs", type=int, default=256); ap.add_argument("--tdist_kmin", type=int, default=1); ap.add_argument("--tdist_kmax", type=int, default=0, help="0 = up to the trajectory length")
    ap.add_argument("--tdist_delta", type=float, default=0.5, help="Huber threshold on the log-distance residual")
    ap.add_argument("--svreg_weight", type=float, default=0.0, help="Dec 17: weight of sliced variance regularisation (arXiv 2611.35007 Eq. 1) on the trained level's state; 0 = off. Replace SIGReg with --sigreg_weight 0")
    ap.add_argument("--svreg_dirs", type=int, default=256, help="random unit directions per step for --svreg_weight")
    ap.add_argument("--freeze_upper_encoder", action="store_true", help="keep the trained level's encoder fixed (with --upper_init encoder|all: the authors' level-2 representation), training only the macro-action encoder, the duration modules and the predictor")
    a = ap.parse_args()
    if os.environ.get("TL_DEV") == "cpu" and os.environ.get("HJEPA_FLUSH_DENORMAL", "1") == "1":  # Dec 4: on CPU the last epoch (learning rate near 1e-7) ran at about 3 s/step against 0.06 before; denormal floats are the suspect
        print("flush denormal:", torch.set_flush_denormal(True), flush=True)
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
    if (a.idm_coeff > 0 or a.emp_coeff > 0 or a.rb_real_coeff > 0) and not float(Lv.get("idm_coeff", 0) or 0):                       # Oct 31: build the IDM module for configs that lack it (Push-T, Cube, AntMaze)
        Lv.idm_coeff = max(a.idm_coeff, a.emp_coeff, a.rb_real_coeff); Lv.idm = OmegaConf.create({"hidden_dim": 256, "action_dim": int(Lv.action_encoder.output_dim)})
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
    if a.ppe_weight > 0:
        _cd = jepa3.dur_embed(torch.zeros(1, 1, device=next(jepa3.parameters()).device)).shape[-1]
        jepa3.configure_ppe(int(Lv.wm.embed_dim), int(_cd), detach=a.ppe_detach); jepa3.to(dev); print(f"ppe head: weight {a.ppe_weight}, detach {a.ppe_detach}", flush=True)
    if a.no_dur_input:                                                                                   # Dec 6 ablation: length loss without the length input
        from models.module import ConstDur
        jepa3.dur_embed = ConstDur(jepa3.dur_embed, 2.0 / jepa3.seg_d_max); jepa3.to(dev)
        print(f"length input removed: the predictor always sees length 2 of {jepa3.seg_d_max}", flush=True)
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
    if a.svreg_weight > 0: print(f"SVReg: weight {a.svreg_weight}, {a.svreg_dirs} random directions per step, std over batch and time; SIGReg weight {a.sigreg_weight if a.reg == 'sigreg' else 0.0}", flush=True)
    if a.skill_vae_beta is not None:                                                        # Dec 22 Skill-JEPA baseline (skillvae.py): conditional VAE over the top-level action with the prior N(0, I)
        from skillvae import attach as _sk_attach; _sk_attach(jepa3, int(Lv.action_encoder.output_dim), int(Lv.wm.embed_dim), a.d_max, int(cache.act.shape[-1]), a.skill_vae_beta, dev)
    params = [p for p in jepa3.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=float(cfg.optimizer.weight_decay))
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    if getattr(a, "const_lr", False): sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)   # Dec 22 (AWM fine-tune): the official AWM code has no scheduler, so the rate stays at --lr; off by default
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
    if a.init_from:                                                                           # Nov 13: continue from an epoch checkpoint's weights
        src = torch.load(a.init_from, map_location="cpu", weights_only=False); jepa3.load_state_dict(src.get_level(a.level).state_dict()); del src
        print(f"initialised from {a.init_from}", flush=True)
    if a.start_epoch is not None:
        first_epoch, first_it, step = int(a.start_epoch), 0, int(a.start_epoch) * a.steps_per_epoch
        for _ in range(step): sched.step()
        print(f"starting at epoch {first_epoch} (global step {step}, lr {sched.get_last_lr()[0]:.2e})", flush=True)
    item_w = None; item_lo = item_hi = None
    if a.start_score or a.start_jitter:                                                       # Nov 13: targeted / perturbed window starts
        offs = sorted((o, e) for e, o in cache.off.items()); off_arr = np.array([o for o, _ in offs]); ep_arr = [e for _, e in offs]
        st_np = starts.cpu().numpy(); idx = np.searchsorted(off_arr, st_np, side="right") - 1
        item_lo = torch.tensor(off_arr[idx], device=dev, dtype=torch.long); item_hi = torch.tensor([off_arr[i] + cache.T2[ep_arr[i]] - span for i in idx], device=dev, dtype=torch.long)
        if a.start_score:
            S = torch.load(a.start_score, map_location="cpu", weights_only=False); key = a.start_key
            z = np.array([S[int(ep_arr[i])][key][int(t)] if int(ep_arr[i]) in S and int(t) < len(S[int(ep_arr[i])][key]) else np.nan for i, t in zip(idx, st_np - off_arr[idx])], dtype=float)
            fin = np.isfinite(z); zs = (z - np.nanmean(z)) / (np.nanstd(z) + 1e-8); zs[~fin] = 0.0
            w = np.exp(-zs / a.start_temp) if a.start_invert else np.exp(zs / a.start_temp); w = w / w.sum(); item_w = torch.tensor(w, device=dev, dtype=torch.float)
            print(f"start sampling: {a.start_score}:{key}, temp {a.start_temp}, invert {a.start_invert}, jitter {a.start_jitter}; finite scores {fin.mean():.2f}; effective sample size {1 / np.sum(w ** 2):.0f} of {len(w)}", flush=True)
    startsC = None
    if getattr(a, "cmp_P", 0) > 0:                                                            # Dec 1: windows of P pieces of m segments for the individual-plan and composition terms
        from segmentation import BoundaryTable as _BT
        _KC = a.cmp_m * a.cmp_P; startsC, _ = table_items(_BT.random_lengths({e: cache.T2[e] for e in cache.eps}, {2: 1.0}, 123), cache, 2 * _KC + 2, n_segments=_KC)
        print(f"composition: {a.cmp_P} pieces of {a.cmp_m} segments, {len(startsC)} windows, every {a.cmp_every} steps, {a.cmp_states} states, weight {a.cmp_coeff} (individual plans x {a.cmp_ind_coeff}), unroll {a.wp_unroll}", flush=True)
    startsL = None
    if getattr(a, "fh_K", 0) > 0:                                                             # Dec 1: windows long enough for a full-horizon plan (K segments of length 2)
        from segmentation import BoundaryTable as _BT
        startsL, _ = table_items(_BT.random_lengths({e: cache.T2[e] for e in cache.eps}, {2: 1.0}, 123), cache, 2 * a.fh_K + 2, n_segments=a.fh_K)
        print(f"full-horizon plans: K {a.fh_K}, {len(startsL)} windows, every {a.fh_every} steps, {a.fh_states} states, weights wp {a.fh_coeff} end {a.fh_coeff * a.fh_end_coeff} act {a.fh_coeff * a.fh_act_coeff}, unroll {a.wp_unroll}", flush=True)
    if a.tdist_weight > 0:
        a._g_td = torch.Generator(device=dev); a._g_td.manual_seed(a.seed + 7 + step)           # its own stream: the main batch sequence stays that of the arm without the term
        print(f"temporal-distance term: weight {a.tdist_weight}, {a.tdist_pairs} pairs/step, k log-uniform in [{a.tdist_kmin}, {a.tdist_kmax or 'T-1'}] lower steps, Huber delta {a.tdist_delta}; "
              f"initial val {tdist_geometry(jepa3, vcache, a)}", flush=True)
    for epoch in range(first_epoch, a.epochs):
        jepa3.train(); run = {}; runc = {}
        tpath_now = os.path.join(run_dir, "segments", f"table_ep{epoch}.npz")
        if not os.path.exists(tpath_now): table.save(tpath_now)                         # the table this epoch trains on, for mid-epoch resumes
        for it in range(first_it if epoch == first_epoch else 0, a.steps_per_epoch):
            sel = torch.multinomial(item_w, a.batch, replacement=True, generator=g) if item_w is not None else torch.randint(len(starts), (a.batch,), device=dev, generator=g)
            st_sel = starts[sel]
            if a.start_jitter: st_sel = torch.minimum(torch.maximum(st_sel + torch.randint(-a.start_jitter, a.start_jitter + 1, (a.batch,), device=dev, generator=g), item_lo[sel]), item_hi[sel])
            emb, act = cache.span(st_sel, span)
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
                    a._progress = step / max(1, total); loss, parts, latent = level3_losses(jepa3, sigreg, emb, act, lens[sel], a)
            if startsC is not None:
                if step % max(1, a.cmp_every) == 0:
                    _eC, _aC = cache.span(startsC[torch.randint(len(startsC), (a.cmp_states,), device=dev, generator=g)], 2 * a.cmp_m * a.cmp_P + 2); _cl = compose_loss(jepa3, _eC, _aC, a.cmp_m, a.cmp_P, a)
                    loss = loss + a.cmp_coeff * max(1, a.cmp_every) * (_cl["cmp_wp"] + _cl["cmp_end"] + a.cmp_ind_coeff * (_cl["ind_wp"] + _cl["ind_end"])); a._cmp_last = {k: float(v) for k, v in _cl.items()}
                parts.update(getattr(a, "_cmp_last", {}))
            if startsL is not None:
                if step % max(1, a.fh_every) == 0:
                    _eL, _aL = cache.span(startsL[torch.randint(len(startsL), (a.fh_states,), device=dev, generator=g)], 2 * a.fh_K + 2); _pl = plan_loss(jepa3, _eL, _aL, a.fh_K, a)
                    loss = loss + a.fh_coeff * max(1, a.fh_every) * (_pl["fh_wp"] + a.fh_end_coeff * _pl["fh_end"] + a.fh_act_coeff * _pl["fh_act"]); a._fh_last = {k: float(v) for k, v in _pl.items()}
                parts.update(getattr(a, "_fh_last", {}))
            if a.tdist_weight > 0:                                                                 # Dec 13: long-range temporal-distance term (positive pairs, one trajectory)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev != "cpu")):
                    _tl, _ts_ = tdist_loss(jepa3, cache, a, a._g_td)
                loss = loss + a.tdist_weight * _tl; parts.update(_ts_)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, float(cfg.trainer.gradient_clip_val)); opt.step(); sched.step(); step += 1
            if a.reg == "ema":
                with torch.no_grad():
                    for pe, po in zip(a._ema_enc.parameters(), jepa3.encoder.parameters()): pe.mul_(a.ema_momentum).add_(po.detach(), alpha=1 - a.ema_momentum)
            if getattr(jepa3, "skill_vae", None) is not None: latent = jepa3.skill_vae.last["mu"]   # Dec 22 Skill-JEPA baseline: the stored set (the planner's clip box) holds posterior means
            jepa3._update_latent_action_queue(latent.detach().float())
            for k, v in parts.items(): run[k] = run.get(k, 0.0) + float(v); runc[k] = runc.get(k, 0) + 1                      # Dec 1: per-key counts (terms computed every Nth step were averaged over all steps and read N times too small)
            if (it + 1) % a.log_every == 0:
                print(f"[Epoch {epoch}/{a.epochs}] step {it + 1}/{a.steps_per_epoch} " + " ".join(f"{k} {v / max(1, runc.get(k, a.log_every)):.4f}" for k, v in run.items()) +
                      f" lr {sched.get_last_lr()[0]:.2e} ({(time.time() - t0) / step * 1000:.0f} ms/step)", flush=True); run = {}; runc = {}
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
