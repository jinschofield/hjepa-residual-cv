"""Level-1 twin of diag_anchor_k.py: do far raw actions keep power in the LOWER level? CPU diagnostic (Dec 4).
usage: diag_anchor_l1.py ENV ARM [ARM ...]     (env AL1_N = number of validation samples, default 600; AL1_CFG = train config override)
For validation frames: h0 = level-1 encoder(frame t), hg = encoder(frame t + frameskip), a* = the normalised action block between them
(frameskip raw actions, flattened, exactly what the level-1 action_embed sees).  step(h, a) is the model's own planner path,
JEPA.rollout with one context frame and one action block (history 1, as in config/eval/*_flat.yaml; includes factored_combine for a
residual / factored level 1).  Measured: predicted displacement ||step(h, a) - h|| / median true displacement for
  k1            action blocks from other random validation positions (in distribution)
  k1.5 .. k4    those blocks scaled about the per-dimension dataset (train) mean of normalised actions   [the definition of diag_anchor_k]
  truek1 .. 4   the state's own true block scaled about the same mean
and, at the true action, the cosine between predicted and true change and the pred/true norm; the same two numbers with the training
context (3 frames, history 3) as a second wiring check.  Merges into results/diag/anchor_l1.json."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omegaconf import OmegaConf
import main_hjepa as M
from l3_cache import load_train_config, build_datasets
H = os.environ["HJEPA_HOME"]; env = sys.argv[1]; arms = sys.argv[2:]; N = int(os.environ.get("AL1_N", 600)); torch.manual_seed(0); torch.set_grad_enabled(False)
out = f"{H}/results/diag/anchor_l1.json"; CTX = 3
cfg_src = os.environ.get("AL1_CFG")
if not cfg_src:
    for arm in arms:                                               # a fully composed config.yaml saved with the run, else the config/train name
        p = f"{H}/ckpts/{env}/{arm}/seed42/config.yaml"
        if os.path.exists(p) and "defaults" not in OmegaConf.load(p): cfg_src = p; break
    cfg_src = cfg_src or {"pusht": "pusht_lewm", "scene": "scene_hjepa_l2", "cube": "cube_hjepa_l2"}[env]
cfg = load_train_config(cfg_src); train, val = build_datasets(cfg, H); fs = int(val.level1["frameskip"])
print(f"{env}: data config {cfg_src}; train {cfg.data.dataset.name}, val {cfg.data.dataset.val_name}; frameskip {fs}; level1.wm {OmegaConf.to_container(cfg.level1.wm, resolve=True)}", flush=True)

# dataset statistics of the normalised actions (train split, the normaliser's own split): mean and 2nd / 98th percentiles per raw dimension, tiled over the block
raw = torch.from_numpy(np.asarray(train.get_col_data("action"))).float(); raw = raw[~torch.isnan(raw).any(dim=1)]
an = M.get_column_normalizer(train, "action", "action")({"action": raw})["action"]; adim = an.shape[1]
sub = an[torch.randperm(len(an))[:200000]]; mu = an.mean(0).repeat(fs); lo = sub.quantile(0.02, 0).repeat(fs); hi = sub.quantile(0.98, 0).repeat(fs)
print(f"normalised train actions: dim {adim}, mean {an.mean(0).tolist()}, std {an.std(0).tolist()}, p2 {lo[:adim].tolist()}, p98 {hi[:adim].tolist()}", flush=True)

# validation samples: CTX + 1 consecutive level-1 frames; the measured transition is frame CTX-1 -> frame CTX
span = (CTX + 1) * fs; rng = np.random.default_rng(0); eps = np.array([e for e in sorted({ep for ep, _ in val.clip_indices}) if int(val.lengths[e]) >= span])
pe = rng.choice(eps, N, replace=True); ps = np.array([rng.integers(0, int(val.lengths[e]) - span + 1) for e in pe])
items = val.load_chunk(pe, ps, ps + span)
batch = {k: torch.stack([torch.as_tensor(it[k]) for it in items]) for k in ("pixels", "proprio", "action") if k in items[0]}
batch["action"] = batch["action"].reshape(N, CTX + 1, -1).float(); M._normalize_uint8_images_on_device(batch)
act = batch["action"]; A_DIM = act.shape[-1]; a_true = act[:, CTX - 1]
assert A_DIM == fs * adim, (A_DIM, fs, adim)
beyond = lambda x: float(((x < lo) | (x > hi)).float().mean())
print(f"samples {N} from {len(set(pe.tolist()))} val episodes; pixels {tuple(batch['pixels'].shape)}; action blocks {tuple(act.shape)} (block = {fs} x {adim}); zero-filled (NaN) action components {float((a_true == 0).float().mean()):.4f}", flush=True)

for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}/seed42/{arm}_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(1); fact = bool(getattr(j, "factored", False))
    emb = torch.cat([j.encode({k: v[i : i + 50] for k, v in batch.items()})["embed_0"].float() for i in range(0, N, 50)])       # (N, CTX+1, D), as l3_cache.encode_level2_episodes
    h0, hg = emb[:, CTX - 1], emb[:, CTX]

    def step(hh, aa, hist=1):
        """The planner's one-step path. hh (B, hist, D) context states, aa (B, S, hist, A) action blocks -> (B, S, D)."""
        info = {"pixels": torch.zeros(hh.shape[0], 1, hist), "embed_0": hh[:, None]}                 # pixels only gives rollout its context length; embed_0 is used as is
        return j.rollout(info, aa, history_size=hist)["predicted_embed_0"][:, :, -1].float()

    true = (hg - h0).norm(dim=-1); med = float(true.median())
    r = {"env": env, "n_samples": N, "frameskip": fs, "action_block_dim": A_DIM, "embed_dim": int(h0.shape[-1]), "factored": fact, "factored_mode": getattr(j, "factored_mode", None) if fact else None,
         "factored_on_embed": bool(getattr(j, "factored_on_embed", False)), "history": 1, "median_true_disp": med, "state_norm_median": float(h0.norm(dim=-1).median()),
         "frac_beyond_p2_p98": beyond(a_true), "real_dist_to_mean_over_std": float(((a_true - mu).norm(dim=1) / a_true.std(0).norm()).mean())}
    pc = step(h0[:, None], a_true[:, None, None])[:, 0] - h0
    r["cos_pred_true_change"] = float(torch.nn.functional.cosine_similarity(pc, hg - h0, dim=-1).mean()); r["pred_over_true_norm"] = float((pc.norm(dim=-1) / true).median())
    r["fit_err_over_true_sq"] = float(((pc + h0 - hg).pow(2).sum(-1) / true.pow(2)).median())
    pc3 = step(emb[:, :CTX], act[:, None, :CTX], hist=CTX)[:, 0] - h0                                  # training context: 3 frames and their 3 action blocks
    r["hist3_cos_pred_true_change"] = float(torch.nn.functional.cosine_similarity(pc3, hg - h0, dim=-1).mean()); r["hist3_pred_over_true_norm"] = float((pc3.norm(dim=-1) / true).median())
    S, A = min(256, N), 64
    def probe(name, make):
        idx = torch.randint(0, N, (S, A)); x = make(a_true[idx]); d = (step(h0[:S, None], x[:, :, None]) - h0[:S, None]).norm(dim=-1) / med
        r[f"disp_{name}_median"] = float(d.median()); r[f"disp_{name}_p95"] = float(d.flatten().quantile(0.95)); r[f"beyond_{name}"] = beyond(x)
    for k in (1.0, 1.5, 2.0, 3.0, 4.0): probe(f"k{k:g}", lambda x, k=k: mu + k * (x - mu))
    for k in (1.0, 1.5, 2.0, 3.0, 4.0):
        d = (step(h0[:, None], (mu + k * (a_true - mu))[:, None, None])[:, 0] - h0).norm(dim=-1) / med
        r[f"disp_truek{k:g}_median"] = float(d.median()); r[f"disp_truek{k:g}_p95"] = float(d.quantile(0.95))
    r["k4_over_k1"] = r["disp_k4_median"] / r["disp_k1_median"]; r["truek4_over_truek1"] = r["disp_truek4_median"] / r["disp_truek1_median"]
    print(f"SANITY {env}/{arm}: n {N}; median_true_disp {med:.4f}; TRUE action cos {r['cos_pred_true_change']:.3f} pred/true {r['pred_over_true_norm']:.3f} (hist3: cos {r['hist3_cos_pred_true_change']:.3f} "
          f"pred/true {r['hist3_pred_over_true_norm']:.3f}); frac beyond p2/p98 {r['frac_beyond_p2_p98']:.4f}; factored {fact} mode {r['factored_mode']}", flush=True)
    rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{arm}"] = r; os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(rep, open(out, "w"), indent=1); print(f"{env}/{arm}", json.dumps(r), flush=True)
print("saved", out)
