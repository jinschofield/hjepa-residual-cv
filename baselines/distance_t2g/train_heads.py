"""Dec 11: train one learned goal-distance head (crl | qrl | hilp) on cached frozen level-2 latents of the TRAINING split
(build_cache.py), score it on the validation split (never fitted), save a checkpoint the planner hook loads (DISTCOST).

Time unit = one planner macro-step = K = 2 level-1 steps (the plain models' fixed stride 2): transitions are (h_t, h_{t+2}),
future goals are h_{t + 2n}, n ~ Geometric(1 - gamma) clipped to the episode end.  Every level-1 phase t is used.

  python train_heads.py --kind qrl --cache <train cache> --val_cache <val cache> --out <head.pt> [--steps N] [--smoke]
Writes <out> and <out>.json (config, losses, validation metrics, parameter count, FLOPs per distance call, wall time).

Dec 13 (baselines/distance_t2g): kind t2g (Yu & Ye, arXiv 2611.05847). Its time unit is ONE level-1 step (= one LeWM model step = 5 env
steps, the paper's unit), not the macro-step: triples (z_t, z_{t+k}, z_{t+k_far}) inside clips of T_clip level-1 steps (24 AntMaze/FourRoom,
16 Push-T/Cube; --t2g_clip), K = min(K_max, T_clip - 1) with K_max = T_clip - 1 (23 / 15), k ~ U{1..K-2}, gap e ~ U{2..K},
k_far = min(k + e, K), anchor t ~ U{0..T_clip-1-k_far}; one triple per clip, batch 128; AdamW lr 5e-5, wd 1e-3, grad-norm clip 1.0; 5 epochs
over all clip start positions of the training split (drop last).  The latents are our level-2 states at every level-1 step (build_cache.py)."""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heads as HD

# Paper settings (DESIGN.md section 2): learning rates, batch sizes and head sizes are the papers' unless marked "ours".
DEF = {"crl":  dict(lr=3e-4, batch=1024, gamma=0.99, head_cfg={}),                                  # CRL offline: batch 1024, (1024,1024), repr 16
       "qrl":  dict(lr=1e-4, lr_lagrange=1e-2, batch=1024, gamma=0.99, head_cfg={}),                # QRL code defaults; batch 1024 is ours (paper 256/4096)
       "hilp": dict(lr=3e-4, batch=1024, gamma=0.99, p_traj=0.625, head_cfg={}),                   # HILP GCRL Table 6
       "t2g":  dict(lr=5e-5, wd=1e-3, clip=1.0, batch=128, epochs=5, k_min=1, delta_min=2, head_cfg={})}  # T2G paper (App. training details)
SMOKE_CFG = {"crl": dict(hidden=(32,), rep=8), "qrl": dict(hidden=(32,), latent=16, proj_hidden=(32,), qdim=64, dim_per_component=8),
             "hilp": dict(hidden=(32,), rep=8), "t2g": dict(hidden=(32, 32), out=16)}


def episode_subset(n, frac, seed):
    """Dec 13 phase 2 (coverage): fixed random subset of the cache's episodes (indices into the cache's episode list, i.e. the level-1
    cache order, identical for every model of one env). The first ceil(frac * n) of one seeded permutation, so smaller subsets nest."""
    if frac >= 1.0: return np.arange(n)
    perm = np.random.default_rng(seed).permutation(n); return np.sort(perm[: int(math.ceil(frac * n))])


class Data:
    def __init__(self, path, device, K=2, ep_frac=1.0, ep_seed=0):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.ep_frac, self.ep_seed, self.kept_eps = ep_frac, ep_seed, None
        if ep_frac < 1.0:                                                                                  # keep only the chosen episodes (states, T, offsets rebuilt)
            Ta = np.asarray(d["T"]).astype(np.int64); oa = np.asarray(d["offsets"]).astype(np.int64); idx = episode_subset(len(Ta), ep_frac, ep_seed)
            d["z"] = torch.cat([d["z"][oa[i]: oa[i] + Ta[i]] for i in idx]); d["T"] = Ta[idx]; d["offsets"] = np.concatenate([[0], np.cumsum(Ta[idx])])
            self.kept_eps = [int(e) for e in np.asarray(d["eps"])[idx]]
        self.z = d["z"].to(device); self.K = K; self.device = device; self.D = int(d["D"]); self.enc_hash = d["enc_hash"]
        T = torch.as_tensor(np.asarray(d["T"]), dtype=torch.long); off = torch.as_tensor(np.asarray(d["offsets"][:-1]), dtype=torch.long)
        ok = T >= K + 1; self.T, self.off = T[ok].to(device), off[ok].to(device)
        self.w = (self.T - K).float(); self.N = int(self.z.shape[0]); self.n_eps = int(ok.sum())
        assert self.n_eps > 0, f"{path}: no episode with >= {K + 1} level-1 steps"

    def starts(self, B, gen):
        e = torch.multinomial(self.w, B, replacement=True, generator=gen)
        t = (torch.rand(B, device=self.device, generator=gen) * (self.T[e] - self.K).float()).long()      # t in [0, T-K-1]
        return e, t

    def future(self, e, t, gamma, gen):
        u = torch.rand(t.shape, device=self.device, generator=gen).clamp(1e-12, 1 - 1e-7)
        n = torch.ceil(torch.log1p(-u) / math.log(gamma)).long().clamp(min=1)                        # Geometric(1 - gamma) on {1, 2, ...}
        n = torch.minimum(n, (self.T[e] - 1 - t) // self.K)                                            # clip to the episode end (same phase)
        return t + self.K * n

    def at(self, e, t):
        return self.z[self.off[e] + t].float()

    def rand_idx(self, B, gen):
        return torch.randint(0, self.N, (B,), device=self.device, generator=gen)


class Clips:
    """T2G clip sampler over a Data cache: every clip start c in [0, T_e - T_clip] of every episode with T_e >= T_clip is one clip."""
    def __init__(self, data, T_clip, k_min=1, delta_min=2):
        self.d = data; self.Tc = int(T_clip); self.K = self.Tc - 1; self.k_min, self.dmin = k_min, delta_min
        assert self.K - self.dmin >= self.k_min, (T_clip, k_min, delta_min)
        ok = data.T >= self.Tc; self.e_ok = torch.nonzero(ok).flatten(); self.nwin = (data.T[ok] - self.Tc + 1).float()
        self.n_clips = int(self.nwin.sum().item()); assert self.n_clips > 0, f"no episode with >= {self.Tc} level-1 steps"

    def triples(self, B, gen):
        dev = self.d.device; K = self.K
        e = self.e_ok[torch.multinomial(self.nwin, B, replacement=True, generator=gen)]                  # clip start uniform over all clips
        c = (torch.rand(B, device=dev, generator=gen) * (self.d.T[e] - self.Tc + 1).float()).long()
        k = torch.randint(self.k_min, K - self.dmin + 1, (B,), device=dev, generator=gen)                # {k_min .. K - delta_min}
        gap = torch.randint(self.dmin, K + 1, (B,), device=dev, generator=gen)                            # {delta_min .. K}
        kf = torch.minimum(k + gap, torch.full_like(k, K))
        t = (torch.rand(B, device=dev, generator=gen) * (self.Tc - kf).float()).long()                   # {0 .. T_clip - 1 - k_far}
        a = c + t; return e, a, a + k, a + kf


def batch_for(kind, data, B, cfg, gen):
    if kind == "t2g":
        e, a, n, f = cfg["clips"].triples(B, gen); return dict(a=data.at(e, a), near=data.at(e, n), far=data.at(e, f))
    e, t = data.starts(B, gen); s = data.at(e, t); sn = data.at(e, t + data.K)
    if kind == "crl":
        return dict(s=s, g_pos=data.at(e, data.future(e, t, cfg["gamma"], gen)))
    if kind == "qrl":
        return dict(s=s, s_next=sn, g_rand=data.z[data.rand_idx(B, gen)].float())
    tg = data.future(e, t, cfg["gamma"], gen); gi_traj = data.off[e] + tg; gi_rand = data.rand_idx(B, gen)
    use_traj = torch.rand(B, device=data.device, generator=gen) < cfg["p_traj"]
    gi = torch.where(use_traj, gi_traj, gi_rand); success = gi == (data.off[e] + t)                  # HIQL/HILP code: reward 0 and mask 0 iff g = s
    return dict(s=s, s_next=sn, g=data.z[gi].float(), success=success)


@torch.no_grad()
def validate(head, data, pow_, gen, n=4000, kmax=23):
    """Scored on the validation split only.  (1) Spearman of head distance and of the planner's own squared latent distance with the true
    macro-step count, within episodes; (2) flatness: cost one macro-step before the goal / cost at the start, for goals N macro-steps
    ahead (true share = (1/N)^pow for a perfect step-count distance, 1/N for pow 1); the plain planner's latent cost sees 0.62-0.71."""
    from scipy.stats import spearmanr
    out = {}; ns = torch.tensor([1, 2, 3, 5, 8, 12, 16, 24, 32], device=data.device)
    e, t = data.starts(n, gen); k = ns[torch.randint(0, len(ns), (n,), device=data.device, generator=gen)]
    k = torch.minimum(k, (data.T[e] - 1 - t) // data.K); keep = k >= 1; e, t, k = e[keep], t[keep], k[keep]
    s, g = data.at(e, t), data.at(e, t + data.K * k); hd = head.distance(s, g).float(); ld = ((s - g) ** 2).sum(-1)
    out["spearman_head_vs_steps"] = float(spearmanr(hd.cpu(), k.cpu()).correlation); out["spearman_latent_vs_steps"] = float(spearmanr(ld.cpu(), k.cpu()).correlation)
    out["head_dist_by_steps"] = {int(m): float(hd[k == m].mean()) for m in ns.tolist() if bool((k == m).any())}
    for N in (4, 8):
        ok = (data.T[e] - 1 - t) // data.K >= N
        if int(ok.sum()) < 50: continue
        ee, tt = e[ok], t[ok]; g = data.at(ee, tt + data.K * N); s0 = data.at(ee, tt); s1 = data.at(ee, tt + data.K * (N - 1))
        r_head = (head.distance(s1, g) ** pow_) / (head.distance(s0, g) ** pow_).clamp_min(1e-9); r_lat = ((s1 - g) ** 2).sum(-1) / ((s0 - g) ** 2).sum(-1).clamp_min(1e-9)
        out[f"flat_N{N}"] = {"head_cost_share_one_step_before": float(r_head.median()), "latent_cost_share_one_step_before": float(r_lat.median()),
                             "perfect_step_count_share": (1.0 / N) ** pow_, "n": int(ok.sum())}
    out["rank_long"] = rank_diag(head, data, gen, kmax=kmax)
    return out


@torch.no_grad()
def rank_diag(head, data, gen, kmax=23, n=3000):
    """T2G Sec. 3.3 style: for offsets k = 1..kmax (level-1 steps) and Delta = 1, share of (t, k) with d(z_t, z_{t+k}) < d(z_t, z_{t+k+1}),
    for the head and for the planner's squared latent distance; "long" = mean over the last five offsets (k = kmax-4..kmax)."""
    ok = data.T >= kmax + 2; eo = torch.nonzero(ok).flatten()
    if len(eo) == 0: return {}
    e = eo[torch.randint(0, len(eo), (n,), device=data.device, generator=gen)]
    t = (torch.rand(n, device=data.device, generator=gen) * (data.T[e] - kmax - 1).float()).long()
    hk, lk = {}, {}
    for k in range(1, kmax + 1):
        s, g1, g2 = data.at(e, t), data.at(e, t + k), data.at(e, t + k + 1)
        hk[k] = float((head.distance(s, g1) < head.distance(s, g2)).float().mean()); lk[k] = float((((s - g1) ** 2).sum(-1) < ((s - g2) ** 2).sum(-1)).float().mean())
    last = list(range(kmax - 4, kmax + 1))
    return {"head_acc_by_k": hk, "latent_acc_by_k": lk, "head_acc_long": float(np.mean([hk[k] for k in last])), "latent_acc_long": float(np.mean([lk[k] for k in last])),
            "head_acc_all": float(np.mean(list(hk.values()))), "latent_acc_all": float(np.mean(list(lk.values())))}


def flops_per_call(head, D, device):
    from torch.utils.flop_counter import FlopCounterMode
    s = torch.randn(1, D, device=device); g = torch.randn(1, D, device=device)
    with FlopCounterMode(display=False) as fc: head.distance(s, g)
    return int(fc.get_total_flops())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=list(HD.KINDS)); ap.add_argument("--cache", required=True); ap.add_argument("--val_cache", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=None); ap.add_argument("--max_minutes", type=float, default=200)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--pow", type=float, default=2.0, help="planner cost = distance ** pow (DISTCOST_POW); used for the flatness report only")
    ap.add_argument("--smoke", action="store_true", help="tiny head, 200 steps, batch 64"); ap.add_argument("--log_every", type=int, default=5000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ep_frac", type=float, default=1.0, help="phase 2: train on this share of the training episodes (fixed subset)")
    ap.add_argument("--ep_seed", type=int, default=0, help="phase 2: seed of the episode-subset permutation")
    ap.add_argument("--t2g_clip", type=int, default=24, help="t2g: clip length in level-1 steps (paper: 24 AntMaze/FourRoom, 16 Push-T/Cube)")
    a = ap.parse_args(); a.steps_given = a.steps is not None; a.steps = 300000 if a.steps is None else a.steps; torch.manual_seed(a.seed); dev = a.device; gen = torch.Generator(device=dev).manual_seed(a.seed)
    cfg = dict(DEF[a.kind]); head_cfg = dict(SMOKE_CFG[a.kind] if a.smoke else cfg["head_cfg"]); steps = 200 if a.smoke else a.steps; B = 64 if a.smoke else cfg["batch"]
    tr = Data(a.cache, dev, ep_frac=a.ep_frac, ep_seed=a.ep_seed); va = Data(a.val_cache, dev); assert tr.enc_hash == va.enc_hash, "train and validation caches come from different encoders"
    if a.kind == "qrl":                                                                                 # global-push offset above most true distances (QRL code comment)
        head_cfg.setdefault("sp_offset", float(max(15.0, 2.0 * int(tr.T.max()) / tr.K)))
    if a.kind == "t2g":
        cfg["clips"] = Clips(tr, a.t2g_clip, cfg["k_min"], cfg["delta_min"]); cfg["T_clip"] = a.t2g_clip; cfg["K_max"] = a.t2g_clip - 1
        cfg["n_clips"] = cfg["clips"].n_clips; cfg["steps_5_epochs"] = cfg["epochs"] * (cfg["n_clips"] // B)
        if not a.smoke: steps = min(a.steps, cfg["steps_5_epochs"]) if a.steps_given else cfg["steps_5_epochs"]
    head = HD.build_head(a.kind, tr.D, head_cfg).to(dev)
    zf = tr.z[torch.randperm(tr.N, generator=torch.Generator().manual_seed(0))[:200000].to(dev)].float(); head.mu.copy_(zf.mean(0)); head.sd.copy_(zf.std(0) + 1e-6); del zf
    if a.kind == "qrl":
        opt = torch.optim.Adam([{"params": head.critic_params(), "lr": cfg["lr"]}, {"params": [head.raw_lagrange], "lr": cfg["lr_lagrange"]}])
    elif a.kind == "hilp":
        opt = torch.optim.Adam(head.critic_params(), lr=cfg["lr"])
    elif a.kind == "t2g":
        opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    else:
        opt = torch.optim.Adam(head.parameters(), lr=cfg["lr"])
    print(f"HEAD {a.kind} din {tr.D} cfg {head_cfg} | train {tr.n_eps} eps {tr.N} states | val {va.n_eps} eps | steps {steps} batch {B} | device {dev}", flush=True)
    t0 = time.time(); hist = []; done = 0
    for it in range(1, steps + 1):
        loss, info = head.loss(**batch_for(a.kind, tr, B, cfg, gen))
        opt.zero_grad(set_to_none=True); loss.backward()
        if a.kind == "t2g": torch.nn.utils.clip_grad_norm_(head.parameters(), cfg["clip"])
        opt.step(); done = it
        if a.kind == "hilp": head.update_target()
        if it % (50 if a.smoke else a.log_every) == 0 or it == steps:
            el = time.time() - t0; info.update(step=it, it_per_s=it / el); hist.append(info)
            print("STEP " + json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in info.items()}), flush=True)
            if el > 60 * a.max_minutes: print(f"time cap {a.max_minutes} min reached at step {it}", flush=True); break
    train_s = time.time() - t0; head.eval()
    val = validate(head, va, a.pow, torch.Generator(device=dev).manual_seed(1), kmax=a.t2g_clip - 1); fl = flops_per_call(head, tr.D, dev)
    n_planner = sum(p.numel() for n, p in head.named_parameters() if not n.startswith(("t_phi", "phi2", "raw_lagrange")))
    n_trained = sum(p.numel() for n, p in head.named_parameters() if not n.startswith("t_phi"))
    meta = {"kind": a.kind, "din": tr.D, "head_cfg": head_cfg, "train_cfg": {k: v for k, v in cfg.items() if k not in ("head_cfg", "clips")}, "batch": B, "steps_done": done,
            "steps_planned": steps, "smoke": a.smoke, "seed": a.seed, "train_seconds": train_s, "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu",
            "params_used_by_planner": int(n_planner), "params_trained": int(n_trained), "flops_per_distance_call_fwd": fl, "val": val, "history": hist,
            "train_cache": a.cache, "val_cache": a.val_cache, "enc_hash": tr.enc_hash, "ep_frac": a.ep_frac, "ep_seed": a.ep_seed, "kept_episode_ids": tr.kept_eps, "train_states": tr.N, "train_eps_used": tr.n_eps, "time_unit": "level-1 step (LeWM model step)" if a.kind == "t2g" else "macro-step = 2 level-1 steps"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(meta, state_dict={k: v.cpu() for k, v in head.state_dict().items()}), a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
    json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print(f"VAL {a.kind} " + json.dumps(val), flush=True)
    print(f"SAVED {a.out} | {done} steps in {train_s:.0f}s | params planner {n_planner} trained {n_trained} | FLOPs/call {fl}", flush=True)


if __name__ == "__main__":
    main()
