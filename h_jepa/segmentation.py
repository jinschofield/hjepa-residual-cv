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
@torch.no_grad()
def level1_error_pass(model, dataset, episodes, device="cuda", history=3, batch_eps=8, normalize=None):
    """{episode: e (T,)}: teacher-forced one-step error of level 1 along each episode (e[t] = error of state t predicted from the
    previous min(t, history) states; e[0] = nan).  `dataset` is the training HDF5Dataset (level-1 frameskip); episodes are padded
    to the longest in a batch and masked."""
    jepa = model.get_level(1); fs = dataset.level1["frameskip"]; out = {}
    for i in range(0, len(episodes), batch_eps):
        eps = episodes[i : i + batch_eps]; Ts = [int(dataset.lengths[e]) // fs for e in eps]; Tm = max(Ts)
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
        info = jepa.encode(dict(batch)); emb, act = info["embed_0"], info["action_0"]
        err = torch.full((len(eps), Tm), float("nan"), device=device)
        for t in range(1, Tm):
            s = max(0, t - history); pred = jepa.predict(emb[:, s:t], act[:, s:t])[:, -1]
            err[:, t] = ((pred - emb[:, t]) ** 2).mean(-1)
        for e, T, row in zip(eps, Ts, err.cpu().numpy()): out[int(e)] = row[:T]
    return out


@torch.no_grad()
def level2_split_pass(model, dataset, table: BoundaryTable, device="cuda", batch=64, normalize=None, d_max=None):
    """For every boundary b_k with b_{k+2} inside the episode: one-step level-2 error at b_{k+1} (e2) and chained two-step error at
    b_{k+2} (e4, the second prediction fed with the first), both in level-2 latent space; returns {ep: (e4 - e2) / e2 per k}."""
    from models.jepa import segment_states_and_actions
    jepa1, jepa2 = model.get_level(1), model.get_level(2); fs = dataset.level1["frameskip"]; d_max = d_max or int(jepa2.seg_d_max)
    triples = [(ep, k) for ep, b in table.bounds.items() for k in range(len(b) - 2)]
    delta = {ep: np.zeros(max(0, len(b) - 2)) for ep, b in table.bounds.items()}
    for i in range(0, len(triples), batch):
        tr = triples[i : i + batch]; items, lens = [], []
        for ep, k in tr:
            b = table.bounds[ep]; s, e = int(b[k]), int(b[k + 2]); items.append(dataset.load_chunk(np.array([ep]), np.array([s * fs]), np.array([(e + 1) * fs]))[0]); lens.append((int(b[k + 1] - b[k]), int(b[k + 2] - b[k + 1])))
        Tm = max(l1 + l2 + 1 for l1, l2 in lens); bt = {}
        for key in ("pixels", "proprio", "action"):
            if key not in items[0]: continue
            xs = []
            for it, (l1, l2) in zip(items, lens):
                x = torch.as_tensor(it[key]); T = l1 + l2 + 1; x = x.reshape(T, -1) if key == "action" else x
                xs.append(torch.cat([x, x[-1:].expand(Tm - T, *x.shape[1:])], 0) if T < Tm else x)
            bt[key] = torch.stack(xs).to(device)
        if normalize is not None: normalize(bt)
        info1 = jepa1.encode(dict(bt)); seg_len = torch.tensor(lens, device=device)                             # (B, 2)
        h, c, _ = segment_states_and_actions(jepa2, info1["embed_0"], info1["action_0"], seg_len, d_max)           # (B, 3, D), (B, 2, D)
        p1 = jepa2.predict(h[:, :1], c[:, :1])[:, -1]
        e2 = ((p1 - h[:, 1]) ** 2).mean(-1)
        p2 = jepa2.predict(torch.stack([h[:, 0], p1], 1), c[:, :2])[:, -1]
        e4 = ((p2 - h[:, 2]) ** 2).mean(-1)
        d = ((e4 - e2) / e2.clamp(min=1e-8)).cpu().numpy()
        for (ep, k), v in zip(tr, d): delta[ep][k] = v
    return delta


def build_table(cfg_seg, model, dataset, episodes, device="cuda", normalize=None, prev: BoundaryTable | None = None):
    """Make the table for the current weights according to cfg_seg.mode."""
    fs = dataset.level1["frameskip"]; n_steps = {int(e): int(dataset.lengths[e]) // fs for e in episodes}
    mode = cfg_seg.mode
    if mode == "fixed":
        return BoundaryTable.fixed(n_steps, int(cfg_seg.stride))
    if mode == "random":
        return BoundaryTable.random_lengths(n_steps, dict(cfg_seg.hist), int(cfg_seg.get("seed", 0)))
    if mode == "rule":
        err = level1_error_pass(model, dataset, episodes, device=device, normalize=normalize)
        return rule_boundaries(err, n_steps, cfg_seg.get("ema_decay", 0.8), cfg_seg.get("quantile", 0.75), int(cfg_seg.d_min), int(cfg_seg.d_max), cfg_seg.get("target_mean"))
    if mode == "split":
        base = BoundaryTable.fixed(n_steps, int(cfg_seg.stride)) if prev is None or not cfg_seg.get("cumulative", False) else prev
        if model is None or not hasattr(model.get_level(2), "dur_head"):
            return base
        delta = level2_split_pass(model, dataset, base, device=device, normalize=normalize, d_max=int(cfg_seg.d_max))
        return split_boundaries(base, delta, cfg_seg.get("quantile"), cfg_seg.get("target_mean"), int(cfg_seg.d_min))
    raise ValueError(mode)
