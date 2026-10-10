"""Mechanism diagnostics.
W1  Why does the split-trained level-3 predictor plan better at stride 2 than the fixed-2 one?  Open-loop rollout error over
    1..5 stride-2 segments on the validation cache, overall and by boundary hardness (quartiles of the fixed-2 model's chained
    error ratio), for both predictors.
W2a What does the level-2 error rule respond to?  Cut rate vs speed and heading-change deciles on validation episodes, using the
    trained seg_rule13 model's level-1 error and the run's final threshold.
W2b Is the rule's length recoverable with more capacity / different inputs?  Held-out cross-entropy of larger heads on the level-1
    cache (state+action, state only, action only) vs the base-rate entropy."""
import json, os, sys, numpy as np, torch
from torch.nn import functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_l3 import Cache, table_items
from segmentation import BoundaryTable, level_error_pass, scores_from_errors
from models.jepa import segment_states_and_actions
from l3_cache import build_datasets, load_train_config
import main_hjepa as M
H = os.environ["HJEPA_HOME"]; dev = "cuda"; rep = {}

# ---------------------------------------------------------------- W1
vc = Cache(f"{H}/l3cache/val.pt", dev); K = 5; span = 1 + K * 2
tab = BoundaryTable.fixed({e: vc.T2[e] for e in vc.eps}, 2)
starts = torch.tensor([vc.off[ep] + int(b) for ep, bb in tab.bounds.items() for b in bb if b + span <= vc.T2[ep]], device=dev)
lens = torch.full((len(starts), K), 2, device=dev, dtype=torch.long)
def rollout_err(j3, emb, act):
    h, c, _ = segment_states_and_actions(j3, emb, act, lens, int(j3.seg_d_max)); hist = h[:, :1]; errs = []
    for k in range(K):
        p = j3.predict(hist[:, -3:], c[:, max(0, k - 2):k + 1])[:, -1:]; hist = torch.cat([hist, p], 1); errs.append(((p[:, 0] - h[:, k + 1]) ** 2).mean(-1))
    e2 = errs[0]; e4 = errs[1]; return torch.stack(errs, 1), (e4 - e2) / e2.clamp(min=1e-8)
with torch.no_grad():
    emb, act = vc.span(starts, span); out = {}
    j_fixed = torch.load(f"{H}/ckpts/ant/l3_fixed2/seed42/l3_fixed2_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval().get_level(3)
    E_fixed, delta_fixed = rollout_err(j_fixed, emb, act); q = torch.quantile(delta_fixed, torch.tensor([0.25, 0.5, 0.75], device=dev)); hard = torch.bucketize(delta_fixed, q)
    for arm in ["l3_fixed2", "l3_split2", "l3_rule13"]:
        j3 = torch.load(f"{H}/ckpts/ant/{arm}/seed42/{arm}_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval().get_level(3)
        E, _ = rollout_err(j3, emb, act)
        out[arm] = {"rollout_err_by_k": [float(v) for v in E.mean(0)], "by_hardness_quartile": {int(qq): [float(v) for v in E[hard == qq].mean(0)] for qq in range(4)}}
    rep["W1_rollout_stride2"] = {"n_starts": int(len(starts)), "hardness": "quartiles of the fixed-2 model's (e4-e2)/e2", **out}
print("W1", json.dumps(rep["W1_rollout_stride2"]), flush=True)

# ---------------------------------------------------------------- W2a
cfg = load_train_config("ant_hjepa_l2"); train, val = build_datasets(cfg, H); eps = sorted({ep for ep, _ in val.clip_indices})[:400]
m2 = torch.load(f"{H}/ckpts/ant/seg_rule13/seed42/seg_rule13_object.ckpt", map_location="cpu", weights_only=False).to(dev).eval()
meta = json.load(open(f"{H}/ckpts/ant/seg_rule13/seed42/segments/stats_ep5.json"))["meta"]; thr, ema = float(meta["threshold"]), float(meta["ema_decay"])
err = level_error_pass(m2, val, eps, 1, device=dev, normalize=M._normalize_uint8_images_on_device); fs = val.level1["frameskip"]
speed, turn, cut, score_all = [], [], [], []
for e in eps:
    T = int(val.lengths[e]) // fs; raw = val._load_slice(e, 0, T * fs, frameskip=fs, apply_transform=False); xy = np.asarray(raw["xy"]).reshape(-1, raw["xy"].shape[-1])[:T, :2]
    v = np.diff(xy, axis=0); sp = np.linalg.norm(v, axis=1); ang = np.arctan2(v[:, 1], v[:, 0]); dang = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)
    s = scores_from_errors(err[e], ema)                       # s[t] > thr -> the rule cuts at t (d_min 1 allows every step)
    for t in range(2, T - 1): speed.append(sp[t]); turn.append(dang[t - 1]); cut.append(float(s[t] > thr)); score_all.append(s[t])
speed, turn, cut, score_all = map(np.array, (speed, turn, cut, score_all))
def by_decile(x, y):
    qs = np.quantile(x, np.linspace(0, 1, 11)); b = np.clip(np.digitize(x, qs[1:-1]), 0, 9); return [float(y[b == i].mean()) for i in range(10)]
from scipy.stats import spearmanr
rep["W2a_rule_vs_kinematics"] = {"steps": int(len(cut)), "cut_rate": float(cut.mean()), "cut_rate_by_speed_decile": by_decile(speed, cut), "cut_rate_by_turn_decile": by_decile(turn, cut),
                                 "rho_score_speed": float(spearmanr(score_all, speed)[0]), "rho_score_turn": float(spearmanr(score_all, turn)[0])}
print("W2a", json.dumps(rep["W2a_rule_vs_kinematics"]), flush=True)

# ---------------------------------------------------------------- W2b
c1 = Cache(f"{H}/l3cache/l1_train.pt", dev); j2 = m2.get_level(2); d_max, d_min = int(j2.seg_d_max), int(j2.seg_d_min)
tabs = sorted(f for f in os.listdir(f"{H}/ckpts/ant/seg_rule13/seed42/segments") if f.startswith("train_ep")); table = BoundaryTable.load(f"{H}/ckpts/ant/seg_rule13/seed42/segments/{tabs[-1]}")
st, ln = table_items(table, c1, 1 + 3 * d_max); perm = torch.randperm(len(st), device=dev); hold, tr = perm[:20000], perm[20000:]
def feats(sel):
    emb, act = c1.span(st[sel], 1 + 3 * d_max)
    with torch.no_grad(): h, c, latent = segment_states_and_actions(j2, emb, act, ln[sel], d_max); return h[:, :-1].reshape(-1, h.shape[-1]), j2.action_embed(latent).reshape(-1, h.shape[-1]), (ln[sel] - d_min).reshape(-1)
res = {}; base = torch.bincount(ln.flatten() - d_min, minlength=d_max - d_min + 1).float(); base = base / base.sum(); res["base_rate_entropy"] = float(-(base * base.log()).sum())
for name, use in [("state+action", (1, 1)), ("state_only", (1, 0)), ("action_only", (0, 1))]:
    D = 384 * sum(use); head = torch.nn.Sequential(torch.nn.Linear(D, 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, d_max - d_min + 1)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
    for it in range(8000):
        hs, as_, y = feats(tr[torch.randint(len(tr), (256,), device=dev)]); x = torch.cat([v for v, u in zip((hs, as_), use) if u], -1)
        loss = F.cross_entropy(head(x), y); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): hs, as_, y = feats(hold); x = torch.cat([v for v, u in zip((hs, as_), use) if u], -1); lg = head(x); res[name] = {"ce": float(F.cross_entropy(lg, y)), "acc": float((lg.argmax(-1) == y).float().mean())}
rep["W2b_rule_length_predictability_L2"] = res; print("W2b", json.dumps(res), flush=True)
os.makedirs(f"{H}/results/diag", exist_ok=True); json.dump(rep, open(f"{H}/results/diag/why.json", "w"), indent=1); print("saved", f"{H}/results/diag/why.json")
