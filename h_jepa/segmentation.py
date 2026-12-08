"""Variable-length segmentation of level-1 streams for H-JEPA (training time).

A BoundaryTable holds, per episode, the level-1 step indices at which level-2 segments start. Tables come from
one of four rules:
  fixed   : every `stride` steps (the paper's grid when stride == 2);
  random  : i.i.d. lengths from a histogram;
  rule    : cut where level 1's one-step error rises above its running average by more than a threshold
            (the "error rule"); the threshold is either a quantile of the positive rises or, with
            `target_mean`, bisected so that the mean segment length matches it;
  split   : start from the fixed grid; at every refresh, where chaining two level-2 steps compounds the
            level-2 error badly relative to one step, insert a boundary in the middle of the second segment.
Rules that need a model are re-applied at the end of every epoch with the current weights (SegmentRefresh).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


class BoundaryTable:
    def __init__(self, bounds: dict[int, np.ndarray], n_steps: dict[int, int], meta: dict | None = None):
        self.bounds = {int(k): np.asarray(v, dtype=np.int64) for k, v in bounds.items()}
        self.n_steps = {int(k): int(v) for k, v in n_steps.items()}
        self.meta = meta or {}

    @classmethod
    def fixed(cls, n_steps: dict[int, int], stride: int):
        return cls({ep: np.arange(0, T, stride) for ep, T in n_steps.items()}, n_steps, dict(mode="fixed", stride=int(stride)))

    @classmethod
    def random_lengths(cls, n_steps: dict[int, int], hist: dict, seed: int):
        ks = np.array(sorted(int(k) for k in hist)); ps = np.array([float(hist[k] if k in hist else hist[str(k)]) for k in ks]); ps = ps / ps.sum()
        rng = np.random.default_rng(seed); b = {}
        for ep, T in n_steps.items():
            cur, out = 0, [0]
            while True:
                cur += int(rng.choice(ks, p=ps))
                if cur > T - 1:
                    break
                out.append(cur)
            b[ep] = np.array(out)
        return cls(b, n_steps, dict(mode="random", hist={str(k): float(p) for k, p in zip(ks, ps)}, seed=int(seed)))

    def lengths(self) -> np.ndarray:
        return np.concatenate([np.diff(v) for v in self.bounds.values() if len(v) > 1])

    def stats(self) -> dict:
        L = self.lengths(); h = np.bincount(L)
        return dict(mean_length=float(L.mean()), n_segments=int(len(L)), hist={int(k): int(v) for k, v in enumerate(h) if v},
                    boundaries_per_episode=float(np.mean([len(v) for v in self.bounds.values()])), episodes=len(self.bounds))

    def save(self, path):
        eps = sorted(self.bounds); counts = np.array([len(self.bounds[e]) for e in eps])
        np.savez(path, eps=np.array(eps), counts=counts, flat=np.concatenate([self.bounds[e] for e in eps]), n_steps=np.array([self.n_steps[e] for e in eps]), meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=True); eps, counts, flat, ns = z["eps"], z["counts"], z["flat"], z["n_steps"]
        bounds, n_steps, pos = {}, {}, 0
        for e, c, T in zip(eps, counts, ns):
            bounds[int(e)] = flat[pos : pos + c]; n_steps[int(e)] = int(T); pos += c
        return cls(bounds, n_steps, json.loads(str(z["meta"])))


# ----------------------------------------------------------------------------------------------------------- rule
def scores_from_errors(err, ema_decay=0.8):
    """score_t = max(e_t / EMA_{t-1} - 1, 0) for t >= 2; EMA over the errors seen so far, started at e_1."""
    T = len(err); s = np.zeros(T); ema = float(err[1]) if T > 1 else 0.0
    for t in range(2, T):
        s[t] = max(float(err[t]) / max(ema, 1e-12) - 1.0, 0.0)
        ema = ema_decay * ema + (1 - ema_decay) * float(err[t])
    return s


def _cut(scores, thr, d_min, d_max, n_steps):
    bounds = {}
    for ep, s in scores.items():
        T = n_steps[ep]; out, last = [0], 0
        for t in range(1, T):
            if t - last >= d_max or (t - last >= d_min and s[t] >= thr):
                out.append(t); last = t
        bounds[ep] = np.array(out)
    return bounds


def hmatch_boundaries(errors: dict, n_steps: dict, target: dict, beta=1.0, ema_decay=0.8, seed=0, d_min=1, d_max=3):
    """Histogram-matched error rule (Nov 3).  At each boundary b the next length d in d_min..d_max is drawn with
    p(d) ~ pi_d * exp(beta * s_{b+d}), s = the one-step surprise score; pi is re-weighted after every episode so the running
    histogram converges to `target` (dict length -> share).  beta = 0 is the random rule with histogram `target`."""
    rng = np.random.default_rng(seed); ds = list(range(d_min, d_max + 1))
    tgt = np.array([float(target.get(d, target.get(str(d), 0.0))) for d in ds]); tgt = tgt / tgt.sum()
    adj = np.ones(len(ds)); counts = np.zeros(len(ds)); bounds = {}
    for ep in sorted(errors):
        s = scores_from_errors(errors[ep], ema_decay); T = n_steps[ep]; out, b = [0], 0
        while True:
            opts = [d for d in ds if b + d < T]
            if not opts: break
            w = np.array([tgt[d - d_min] * adj[d - d_min] * np.exp(beta * min(float(s[b + d]), 10.0)) for d in opts]); w = w / w.sum()
            d = opts[rng.choice(len(opts), p=w)]; b += d; out.append(b); counts[d - d_min] += 1
        bounds[ep] = np.array(out)
        freq = counts / max(counts.sum(), 1.0); adj = np.clip(tgt / np.maximum(freq, 1e-3), 0.2, 5.0)       # drift correction
    return BoundaryTable(bounds, n_steps, dict(mode="hmatch", target={str(d): float(t) for d, t in zip(ds, tgt)}, beta=float(beta), seed=int(seed)))


def hdens_boundaries(errors: dict, n_steps: dict, target: dict, beta=1.0, seed=0, d_min=1, d_max=3, calibrate=True, z_precomputed: dict | None = None):
    """Uncertainty-density rule (Nov 3, user): more waypoints where the lower level is uncertain.  At boundary b the local
    uncertainty is z_b, the standardised log of the lower level's mean one-step error over the next d_max steps.  The next length
    is drawn with p(d) ~ pi_d * exp(-beta * (d - mean_d) * z_b): high uncertainty favours short segments, low favours long.
    pi is re-weighted after every episode so the running histogram converges to `target`; beta = 0 is the random rule."""
    rng = np.random.default_rng(seed); ds = list(range(d_min, d_max + 1)); mid = float(np.mean(ds))
    tgt = np.array([float(target.get(d, target.get(str(d), 0.0))) for d in ds]); tgt = tgt / tgt.sum()
    loc = {}
    for ep, e in errors.items():
        e = np.asarray(e, dtype=float); e = np.where(np.isfinite(e), e, np.nan); T = len(e); w = np.full(T, np.nan)
        for t in range(0, T - 1): w[t] = np.log(np.nanmean(e[t + 1 : t + 1 + d_max]) + 1e-8)
        loc[ep] = w
    allw = np.concatenate([v[~np.isnan(v)] for v in loc.values()]); mu, sd = float(allw.mean()), float(allw.std() + 1e-8)
    zs = {ep: np.clip(np.nan_to_num((loc[ep] - mu) / sd, nan=0.0), -3.0, 3.0) for ep in errors}
    if z_precomputed is not None:                                                # Nov 9 (UG-STR): an external per-step standardised score replaces the error window
        zs = {ep: np.clip(np.nan_to_num(np.asarray(z_precomputed[ep], dtype=float), nan=0.0), -3.0, 3.0) for ep in errors}
    def build(adj, rng):
        bounds = {}; counts = np.zeros(len(ds))
        for ep in sorted(errors):
            T = n_steps[ep]; z = zs[ep]; out, b = [0], 0
            while True:
                opts = [d for d in ds if b + d < T]
                if not opts: break
                zb = float(z[b]) if b < len(z) else 0.0
                p = np.array([tgt[d - d_min] * adj[d - d_min] * np.exp(-beta * (d - mid) * zb) for d in opts]); p = np.nan_to_num(p, nan=0.0, posinf=1e6); p = p / p.sum() if p.sum() > 0 else np.full(len(opts), 1.0 / len(opts))
                d = opts[rng.choice(len(opts), p=p)]; b += d; out.append(b); counts[d - d_min] += 1
            bounds[ep] = np.array(out)
        return bounds, counts / max(counts.sum(), 1.0)
    adj = np.ones(len(ds))                                                       # calibrate the per-length offsets so the realised histogram matches the target
    for it in range(6 if calibrate else 1):
        bounds, freq = build(adj, np.random.default_rng(seed))
        if not calibrate or np.abs(freq - tgt).max() < 0.01: break
        adj = np.clip(adj * (tgt / np.maximum(freq, 1e-3)), 1e-2, 1e2)
    return BoundaryTable(bounds, n_steps, dict(mode="hdens", target={str(d): float(t) for d, t in zip(ds, tgt)}, beta=float(beta), seed=int(seed), mu=mu, sd=sd, adj=[float(x) for x in adj], passes=it + 1))


def snap_boundaries(errors: dict, n_steps: dict, stride=2, ema_decay=0.8, shift=1, d_min=1, d_max=3):
    """Surprise-aligned grid (Nov 3): start from a fixed grid and move each boundary by at most `shift` steps to the position
    of highest surprise score in its window, keeping the order of boundaries and every length within d_min..d_max."""
    bounds = {}
    for ep in sorted(errors):
        s = scores_from_errors(errors[ep], ema_decay); T = n_steps[ep]; grid = list(range(0, T, stride)); out = [0]
        for g in grid[1:]:
            lo, hi = max(out[-1] + d_min, g - shift), min(T - 1, g + shift, out[-1] + d_max)
            if lo > hi: continue
            cands = list(range(lo, hi + 1)); b = max(cands, key=lambda t: (float(s[t]), -abs(t - g))); out.append(b)
        bounds[ep] = np.array(out)
    return BoundaryTable(bounds, n_steps, dict(mode="snap", stride=int(stride), shift=int(shift)))


def rule_boundaries(errors: dict, n_steps: dict, ema_decay=0.8, quantile=0.75, d_min=2, d_max=6, target_mean=None):
    scores = {ep: scores_from_errors(e, ema_decay) for ep, e in errors.items()}
    pos = np.concatenate([s[s > 0] for s in scores.values()]) if scores else np.zeros(0)
    if target_mean is not None and len(pos):
        lo, hi = 0.0, 1.0
        for _ in range(18):                                            # mean length is monotone in the quantile
            q = 0.5 * (lo + hi); t_ = float(np.quantile(pos, q)); b = _cut(scores, t_, d_min, d_max, n_steps)
            L = np.concatenate([np.diff(v) for v in b.values() if len(v) > 1])
            if L.mean() < target_mean: lo = q
            else: hi = q
        quantile = 0.5 * (lo + hi)
    thr = float(np.quantile(pos, quantile)) if len(pos) else float("inf")
    bounds = _cut(scores, thr, d_min, d_max, n_steps)
    return BoundaryTable(bounds, n_steps, dict(mode="rule", ema_decay=ema_decay, quantile=quantile, d_min=d_min, d_max=d_max, threshold=thr, target_mean=target_mean))


def split_boundaries(base: BoundaryTable, delta: dict, quantile=None, target_mean=None, min_len=1):
    """`delta[ep]`: per boundary k (k = 0 .. len(bounds)-3), the relative excess of the chained two-step level-2 error over the
    one-step error, (e4 - e2) / e2.  Where delta exceeds the threshold, the SECOND segment after boundary k is split at its
    midpoint (a subgoal is added between the first subgoal and the four-step one).  The threshold is a quantile of all deltas,
    or bisected so the mean length matches `target_mean`."""
    allv = np.concatenate([v for v in delta.values() if len(v)]) if delta else np.zeros(0)

    def apply(thr):
        out = {}
        for ep, b in base.bounds.items():
            b = list(b); add = set()
            for k, d in enumerate(delta.get(ep, [])):
                if d >= thr and k + 2 < len(b):
                    s, e = b[k + 1], b[k + 2]
                    if e - s >= 2 * min_len: add.add(s + (e - s) // 2)
            out[ep] = np.array(sorted(set(b) | add))
        return out

    if target_mean is not None and len(allv):
        lo, hi = 0.0, 1.0
        for _ in range(18):
            q = 0.5 * (lo + hi); bb = apply(float(np.quantile(allv, q)))
            L = np.concatenate([np.diff(v) for v in bb.values() if len(v) > 1])
            if L.mean() < target_mean: lo = q                     # too many splits -> raise the threshold
            else: hi = q
        quantile = 0.5 * (lo + hi)
    thr = float(np.quantile(allv, quantile)) if len(allv) else float("inf")
    return BoundaryTable(apply(thr), base.n_steps, dict(mode="split", base=base.meta, quantile=quantile, threshold=thr, target_mean=target_mean))


# ------------------------------------------------------------------------------------------------ model passes
def _batch_episodes(dataset, eps, Ts, device, normalize):
    """Whole episodes (pixels / proprio / action at level-1 steps), padded to the longest by repeating the last step."""
    fs = dataset.level1["frameskip"]; Tm = max(Ts)
    items = [dataset.load_chunk(np.array([e]), np.array([0]), np.array([T * fs]))[0] for e, T in zip(eps, Ts)]
    batch = {}
    for k in ("pixels", "proprio", "action"):
        if k not in items[0]: continue
        xs = []
        for it, T in zip(items, Ts):
            x = torch.as_tensor(it[k]); x = x.reshape(T, -1) if k == "action" else x
            xs.append(torch.cat([x, x[-1:].expand(Tm - T, *x.shape[1:])], 0) if T < Tm else x)
        batch[k] = torch.stack(xs).to(device)
    if normalize is not None: normalize(batch)
    return batch


def _batch_spans(dataset, spans, device, normalize):
    """spans: list of (episode, first level-1 step, number of level-1 steps); padded to the longest by repeating the last step."""
    fs = dataset.level1["frameskip"]; Tm = max(n for _, _, n in spans); batch = {}
    items = [dataset.load_chunk(np.array([ep]), np.array([s * fs]), np.array([(s + n) * fs]))[0] for ep, s, n in spans]
    for key in ("pixels", "proprio", "action"):
        if key not in items[0]: continue
        xs = []
        for it, (_, _, n) in zip(items, spans):
            x = torch.as_tensor(it[key]); x = x.reshape(n, -1) if key == "action" else x
            xs.append(torch.cat([x, x[-1:].expand(Tm - n, *x.shape[1:])], 0) if n < Tm else x)
        batch[key] = torch.stack(xs).to(device)
    if normalize is not None: normalize(batch)
    return batch


@torch.no_grad()
def encode_to_level(model, batch, level):
    """(states, action embeddings) at the resolution of `level` through the official chunking of the levels in between."""
    info = model.get_level(1).encode(dict(batch)); emb, act = info["embed_0"], info["action_0"]
    for L in range(2, level + 1):
        jepa = model.get_level(L)
        info = jepa.encode({f"embed_{L-1}": emb, "action": act}, key=f"embed_{L-1}", chunk_temporal_inputs=True); emb, act = info["embed_0"], info["action_0"]
    return emb, act


def level_length(T1, model, level):
    """Length at `level` of an episode with T1 level-1 steps (window 1 at every level)."""
    T = int(T1)
    for L in range(2, level + 1): T = (T - 1) // int(model.get_level(L).temporal_stride) + 1
    return T


@torch.no_grad()
def level_error_pass(model, dataset, episodes, level=1, device="cuda", history=3, batch_eps=8, normalize=None):
    """{episode: e (T_level,)}: teacher-forced one-step error of `level` along each episode (e[0] = nan)."""
    jepa = model.get_level(level); fs = dataset.level1["frameskip"]; out = {}
    for i in range(0, len(episodes), batch_eps):
        eps = episodes[i : i + batch_eps]; Ts = [int(dataset.lengths[e]) // fs for e in eps]
        emb, act = encode_to_level(model, _batch_episodes(dataset, eps, Ts, device, normalize), level); Tm = emb.shape[1]
        err = torch.full((len(eps), Tm), float("nan"), device=device)
        for t in range(1, Tm):
            s = max(0, t - history); pred = jepa.predict(emb[:, s:t], act[:, s:t])[:, -1]
            err[:, t] = ((pred - emb[:, t]) ** 2).mean(-1)
        for e, T, row in zip(eps, Ts, err.cpu().numpy()): out[int(e)] = row[: level_length(T, model, level)]
    return out


def level1_error_pass(model, dataset, episodes, device="cuda", history=3, batch_eps=8, normalize=None):
    return level_error_pass(model, dataset, episodes, 1, device, history, batch_eps, normalize)


@torch.no_grad()
def split_pass(model, dataset, table: BoundaryTable, level=2, level_stride=1, device="cuda", batch=64, normalize=None, d_max=None):
    """For every boundary b_k with b_{k+2} inside the episode: one-step error of the segmented `level` at b_{k+1} (e2) and chained
    two-step error at b_{k+2} (e4); returns {ep: (e4 - e2) / e2 per k}.  Table units = steps of level-1 below; level_stride = level-1
    steps per unit."""
    from models.jepa import segment_states_and_actions
    jepa = model.get_level(level); d_max = d_max or int(jepa.seg_d_max)
    triples = [(ep, k) for ep, b in table.bounds.items() for k in range(len(b) - 2)]
    delta = {ep: np.zeros(max(0, len(b) - 2)) for ep, b in table.bounds.items()}
    for i in range(0, len(triples), batch):
        tr = triples[i : i + batch]
        spans = [(ep, int(table.bounds[ep][k]) * level_stride, (int(table.bounds[ep][k + 2]) - int(table.bounds[ep][k])) * level_stride + 1) for ep, k in tr]
        lens = torch.tensor([(int(table.bounds[ep][k + 1] - table.bounds[ep][k]), int(table.bounds[ep][k + 2] - table.bounds[ep][k + 1])) for ep, k in tr], device=device)
        emb, act = encode_to_level(model, _batch_spans(dataset, spans, device, normalize), level - 1)
        h, c, _ = segment_states_and_actions(jepa, emb, act, lens, d_max)
        p1 = jepa.predict(h[:, :1], c[:, :1])[:, -1]; e2 = ((p1 - h[:, 1]) ** 2).mean(-1)
        p2 = jepa.predict(torch.stack([h[:, 0], p1], 1), c[:, :2])[:, -1]; e4 = ((p2 - h[:, 2]) ** 2).mean(-1)
        d = ((e4 - e2) / e2.clamp(min=1e-8)).cpu().numpy()
        for (ep, k), v in zip(tr, d): delta[ep][k] = v
    return delta


def level2_split_pass(model, dataset, table, device="cuda", batch=64, normalize=None, d_max=None):
    return split_pass(model, dataset, table, 2, 1, device, batch, normalize, d_max)


def build_table(cfg_seg, model, dataset, episodes, device="cuda", normalize=None, prev: BoundaryTable | None = None, level=2, level_stride=1):
    """Make the table for the current weights according to cfg_seg.mode.  `level` is the segmented level; table units are steps
    of the level below it (level_stride level-1 steps each)."""
    fs = dataset.level1["frameskip"]; n_steps = {int(e): (int(dataset.lengths[e]) // fs - 1) // int(level_stride) + 1 for e in episodes}
    mode = cfg_seg.mode
    if mode == "fixed":
        return BoundaryTable.fixed(n_steps, int(cfg_seg.stride))
    if mode == "random":
        return BoundaryTable.random_lengths(n_steps, dict(cfg_seg.hist), int(cfg_seg.get("seed", 0)))
    if mode == "rule":                                             # cut where the level below's one-step error rises above its EMA
        err = level_error_pass(model, dataset, episodes, level - 1, device=device, normalize=normalize)
        return rule_boundaries(err, n_steps, cfg_seg.get("ema_decay", 0.8), cfg_seg.get("quantile", 0.75), int(cfg_seg.d_min), int(cfg_seg.d_max), cfg_seg.get("target_mean"))
    if mode == "split":
        base = BoundaryTable.fixed(n_steps, int(cfg_seg.stride)) if prev is None or not cfg_seg.get("cumulative", False) else prev
        if model is None or not hasattr(model.get_level(level), "dur_head"):
            return base
        delta = split_pass(model, dataset, base, level, level_stride, device=device, normalize=normalize, d_max=int(cfg_seg.d_max))
        return split_boundaries(base, delta, cfg_seg.get("quantile"), cfg_seg.get("target_mean"), int(cfg_seg.d_min))
    raise ValueError(mode)


def score_boundaries(scores: dict, n_steps: dict, target_mean=2.0, d_min=1, d_max=3, iters=30):
    """Scoring rule (Nov 20): boundaries maximise the summed per-step score of the chosen waypoints minus lambda per segment, with every
    segment length in [d_min, d_max]; lambda is found by bisection so that the mean segment length over all episodes equals target_mean.
    scores: {episode: (T,) float32, NaN = undefined (replaced by the episode's median)}. Dynamic programme vectorised over episodes."""
    eps = sorted(n_steps); Tm = max(n_steps[e] for e in eps); E = len(eps)
    S = np.full((E, Tm), -1e9, np.float32)
    for i, e in enumerate(eps):
        s = np.asarray(scores.get(e, np.zeros(n_steps[e])), np.float32).copy(); med = np.nanmedian(s) if np.isfinite(s).any() else 0.0
        s[~np.isfinite(s)] = med; S[i, : n_steps[e]] = s[: n_steps[e]]
    Ts = np.array([n_steps[e] for e in eps]); lo, hi = float(np.nanmin(S[S > -1e8])) - 1.0, float(np.nanmax(S[S > -1e8])) + 1.0
    def solve(lam):
        V = np.full((E, Tm), -np.inf, np.float32); V[:, 0] = 0.0; arg = np.zeros((E, Tm), np.int64)
        for t in range(1, Tm):
            best, bl = np.full(E, -np.inf, np.float32), np.zeros(E, np.int64)
            for L in range(d_min, d_max + 1):
                if t - L < 0: break
                cand = V[:, t - L] + S[:, t] - lam; better = cand > best; best[better] = cand[better]; bl[better] = L
            V[:, t] = best; arg[:, t] = bl
        bounds = {}; total_len = 0; total_seg = 0
        for i, e in enumerate(eps):
            T = Ts[i]; last = max(range(max(1, T - d_max), T), key=lambda t: V[i, t]) if T > 1 else 0
            b = [last]
            while b[-1] > 0: b.append(b[-1] - arg[i, b[-1]])
            b = np.array(b[::-1], np.int64); bounds[e] = b; total_len += int(b[-1]); total_seg += len(b) - 1
        return bounds, (total_len / max(total_seg, 1))
    for _ in range(iters):                       # larger lambda -> fewer boundaries -> longer segments
        lam = (lo + hi) / 2; bounds, mean = solve(lam)
        if mean < target_mean: lo = lam
        else: hi = lam
    bounds, mean = solve((lo + hi) / 2)
    return BoundaryTable(bounds, n_steps, dict(mode="score", target_mean=float(target_mean), lam=float((lo + hi) / 2), realised_mean=float(mean), d_min=int(d_min), d_max=int(d_max)))
