"""Dec 5: can the LOWER level reach the waypoint the top level hands down?  CPU only.
usage: diag_l1_reach_wp.py ENV ARM [ARM ...]      (ARM without the _fd2 suffix; the evaluation twin <ARM>_fd2 is loaded)
env vars: L1R_N starts (128), L1R_SPLIT=train + L1R_CACHE (starts from the train cache), L1R_TAG (suffix of the result key), L1R_S level-1 samples (default: the eval config's num_samples), L1R_CACHE, L1R_CHUNK (envs x samples per GD batch).

Per arm, on N validation start states (test / pool episodes split as diag_waypoint.py):
 1. top-level search = diag_waypoint.py's "plan" regime (K = planner horizon, goal = real state D segments ahead, 16 samples, AdamW lr 0.1,
    90 steps, clip to the 2nd/98th percentile of real macro-actions); waypoint 1 = the imagined level-2 state after the first macro-action.
 2. lower-level search toward that waypoint with the planner's own cost: hierarchical_solver.LevelCostModel(level 1, [level 2]).get_cost with
    goal_embed_0 = waypoint, goal_embed_0_in_upper_space = True, subgoal_steps = 2 (the forced length).  That is: JEPA.rollout of level 1 from
    the cached level-1 state over 2 blocks of `action_block` raw normalised actions (history 1), every predicted state encoded by the level-2
    encoder (stride 1), the one at step 2 compared with the waypoint, cost = squared error summed over the level-2 dimensions
    (JEPA.criterion, cost_last_n 1).  With subgoal_steps the action cost is not applied (get_cost sets action_for_cost = None), as in the planner.
    The search re-implements stable_worldmodel.solver.GradientSolver batched over starts: start = prior mean (queue mean, else 0) for sample 0
    and mean + N(0, std) for the others, AdamW with the config's lr, n_steps, action noise, clip to the queue's 2/98 percentiles when the level
    has a queue, early stop per start (min 30 steps, patience 5, relative delta 1e-2 on the best sample's cost), best sample by final cost.
 3. the same search with the TRUE level-2 state one segment (2 level-1 steps) ahead as the target, and the level-1 rollout with the TRUE actions.
Reported (medians over starts; cost = squared level-2 distance, `left` = final / at the start state):
  l1_cost_left, l1_cost_left_true, act_out_of_range, wp_dist_over_true, true_act_cost_left, cos_ach_true.  Merges into results/diag/l1_reach_wp.json."""
import fcntl, json, os, sys, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.append(os.path.dirname(HERE))
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
import main_hjepa as M
from l3_cache import load_train_config, build_datasets
from train_l3 import Cache, segment_states_and_actions
from hierarchical_solver import LevelCostModel
H = os.environ["HJEPA_HOME"]; env, arms = sys.argv[1], sys.argv[2:]; torch.manual_seed(0)
KD = {"ant": (9, 3), "fourroom": (12, 6), "pusht": (8, 8), "cube": (2, 2)}[env]; NSEG = max(4, KD[1]); SEGLEN = 2
cpath = os.environ.get("L1R_CACHE") or f"{H}/l3cache/{ {'ant': 'l1_val.pt', 'pusht': 'pusht_l1_val.pt', 'cube': 'cube_l1_val.pt', 'fourroom': 'fourroom_l1_val.pt'}[env] }"
N = int(os.environ.get("L1R_N", 128)); S = 16; out = f"{H}/results/diag/l1_reach_wp.json"

# the planner's lower-level settings, from the evaluation config itself
with initialize_config_dir(config_dir=os.path.join(HERE, "config", "eval"), version_base=None): ecfg = compose(config_name=f"{env}_l2_seg")
s1 = ecfg.solver.solvers.level1; p1 = ecfg.hierarchical_plan_config.level1
STEPS, LR, VAR, NOISE = int(s1.n_steps), float(s1.optimizer_kwargs.lr), float(s1.var_scale), float(s1.action_noise)
S1_REAL = int(s1.num_samples); S1 = int(os.environ.get("L1R_S", S1_REAL)); BLOCK = int(p1.action_block); CLN = int(p1.cost_last_n); SEED = int(ecfg.seed)
MIN_ITS, PATIENCE, REL = 30, 5, 1e-2                                   # GradientSolver defaults (the eval configs do not override them)
CHUNK = int(os.environ.get("L1R_CHUNK", 3200))
print(f"{env}: level-1 solver {s1._target_} n_steps {STEPS} lr {LR} samples {S1} (config {S1_REAL}) var_scale {VAR} noise {NOISE}; block {BLOCK}, cost_last_n {CLN}, "
      f"action_cost_weight {p1.action_cost_weight} (not applied with subgoal_steps); level-1 horizon = forced segment length {SEGLEN}; top K, D = {KD}", flush=True)

# validation starts (as diag_waypoint.py; the (episode, step) of every test start is kept to read its true raw actions)
vc = Cache(cpath, "cpu"); rng = np.random.default_rng(0); eps = [e for e in vc.eps if vc.T2[e] >= 2 * NSEG + 2]; rng.shuffle(eps); eps = eps[:3000]
n_test = max(8, len(eps) // 3); test_eps, pool_eps = eps[:n_test], eps[n_test:]
def items(ep_list, per_ep, cap):
    o = []
    for e in ep_list:
        T = vc.T2[e]; ks = np.arange(0, T - (2 * NSEG + 2) + 1, 2)
        for k in rng.choice(ks, min(per_ep, len(ks)), replace=False): o.append((e, int(k)))
    o = [o[i] for i in rng.permutation(len(o))][:cap]; return o, torch.as_tensor([vc.off[e] + k for e, k in o], dtype=torch.long)
ek_test, st_test = items(test_eps, max(1, int(np.ceil(N / len(test_eps)))), N); _, st_pool = items(pool_eps, max(1, int(np.ceil(4096 / len(pool_eps)))), 4096)
n = len(ek_test); ix = torch.arange(n)
print(f"cache {cpath}: {len(vc.eps)} episodes, {len(eps)} long enough; {n} test starts from {len(set(e for e, _ in ek_test))} episodes; pool {len(st_pool)} starts from {len(pool_eps)} episodes", flush=True)

# datasets: true raw (normalised) action blocks of each test start, and the train split's 2nd / 98th percentiles (as diag_anchor_l1.py)
cfg_src = next((p for p in (f"{H}/ckpts/{env}/{a}_fd2/seed42/config.yaml" for a in arms) if os.path.exists(p) and "defaults" not in OmegaConf.load(p)), None)
cfg = load_train_config(cfg_src); train, val = build_datasets(cfg, H); fs = int(val.level1["frameskip"]); assert fs == BLOCK, (fs, BLOCK)
raw = torch.from_numpy(np.asarray(train.get_col_data("action"))).float(); raw = raw[~torch.isnan(raw).any(dim=1)]
an = M.get_column_normalizer(train, "action", "action")({"action": raw})["action"]; adim = an.shape[1]
sub = an[torch.randperm(len(an))[:200000]]; lo_a = sub.quantile(0.02, 0).repeat(fs); hi_a = sub.quantile(0.98, 0).repeat(fs); A = fs * adim
beyond = lambda x: ((x < lo_a) | (x > hi_a)).float().flatten(1).mean(1)
pe = np.array([e for e, _ in ek_test]); ps = np.array([k * fs for _, k in ek_test])
its = (train if os.environ.get("L1R_SPLIT") == "train" else val).load_chunk(pe, ps, ps + SEGLEN * fs)          # L1R_SPLIT=train with L1R_CACHE=<train cache>: starts from training episodes
a_true = torch.nan_to_num(torch.stack([torch.as_tensor(it["action"]).float().reshape(SEGLEN, -1) for it in its])); assert a_true.shape == (n, SEGLEN, A), a_true.shape
print(f"data config {cfg_src}; frameskip {fs}; raw action dim {adim}; block dim {A}; train p2 {lo_a[:adim].tolist()} p98 {hi_a[:adim].tolist()}; true blocks beyond p2/p98 {float(beyond(a_true).mean()):.4f}", flush=True)

def nn_dist(X, P):
    return torch.cat([torch.cdist(X[k:k + 512], P).min(1).values for k in range(0, X.shape[0], 512)])
def med(x): return float(torch.as_tensor(x).float().median())
cos = torch.nn.functional.cosine_similarity

for arm in arms:
    ck = f"{H}/ckpts/{env}/{arm}_fd2/seed42/{arm}_fd2_object.ckpt"
    if not os.path.exists(ck): print("skip (no checkpoint)", arm, flush=True); continue
    try:
        t0 = time.time(); m = torch.load(ck, map_location="cpu", weights_only=False).eval(); j = m.get_level(2); j1 = m.get_level(1); d_max = int(j.seg_d_max); fact = bool(getattr(j, "factored", False))
        for p in m.parameters(): p.requires_grad_(False)
        # ---------------------------------------------------------------- 1. top-level search, diag_waypoint.py "plan" regime
        dur_emb = j.dur_embed(torch.full((1, 1, 1), 2 / d_max)).float()
        def step(h, a):
            e_ = j.predict(h[:, None], j.action_embed(a[:, None]).float() + dur_emb)[:, 0]
            return e_ if not fact else j.factored_combine(h[:, None], a[:, None], torch.full((h.shape[0], 1), 2.0), e_[:, None])[:, 0]
        def encode(st):
            e2, a2 = vc.span(st, 2 * NSEG + 2)
            with torch.no_grad(): h, _, lat = segment_states_and_actions(j, e2, a2, torch.full((e2.shape[0], NSEG), 2, dtype=torch.long), d_max)
            return h.float(), lat.float(), e2, a2
        hT, aT, zT, eaT = encode(st_test); hP, aP, _, _ = encode(st_pool)
        codes = aP.reshape(-1, aP.shape[-1]); lo, hi = codes.quantile(0.02, 0), codes.quantile(0.98, 0); h0 = hT[:, 0]; h1 = hT[:, 1]; z0 = zT[:, 0]
        def rollout(a_):
            hs, cur = [], h0.repeat_interleave(a_.shape[0] // n, 0)
            for k in range(a_.shape[1]): cur = step(cur, a_[:, k]); hs.append(cur)
            return torch.stack(hs, 1)
        K, D = KD; g = hT[:, D]; d0sq = ((h0 - g) ** 2).sum(-1).clamp_min(1e-12)
        gen = torch.Generator().manual_seed(0); a = (lo + (hi - lo) * torch.rand(n * S, K, codes.shape[1], generator=gen)).requires_grad_(True); opt = torch.optim.AdamW([a], lr=0.1)
        gg = g[:, None].expand(-1, S, -1).reshape(n * S, -1); dd = d0sq[:, None].expand(-1, S).reshape(-1)
        for _ in range(90):
            c = ((rollout(a)[:, -1] - gg) ** 2).sum(-1) / dd; opt.zero_grad(); c.sum().backward(); opt.step()
            with torch.no_grad(): a.copy_(torch.minimum(torch.maximum(a, lo), hi))
        with torch.no_grad():
            way = rollout(a); c = (((way[:, -1] - gg) ** 2).sum(-1) / dd).view(n, S); b = c.argmin(1); w1 = way.view(n, S, K, -1)[ix, b][:, 0].detach(); top_cost = c[ix, b]
        t_top = time.time() - t0
        # ---------------------------------------------------------------- 2. the planner's lower-level cost and search
        lcm = LevelCostModel(model=j1, upper_models=[j]); q = lcm.get_latent_action_queue()
        if torch.is_tensor(q) and q.numel() > 0 and q.ndim == 2 and q.shape[1] == A:
            q = q.detach().float(); mean, std = q.mean(0), q.std(0, unbiased=False).clamp_min(1e-4); clip = (q.quantile(0.02, 0), q.quantile(0.98, 0)); prior = f"queue {tuple(q.shape)}"
        else: mean, std, clip, prior = torch.zeros(A), torch.ones(A), None, "none (mean 0, std 1, no clip)"
        std = std * VAR
        def l1_info(z, goal, s):
            b_ = z.shape[0]
            return {"pixels": torch.zeros(b_, s, 1), "embed_0": z[:, None, None].expand(b_, s, 1, -1), "goal_embed_0": goal[:, None, None].expand(b_, s, 1, -1),
                    "goal_embed_0_in_upper_space": True, "subgoal_steps": torch.full((b_, s, 1), SEGLEN, dtype=torch.long), "cost_last_n": CLN,
                    "intermediate_cost_weight": 1.0, "action_cost_weight": float(p1.action_cost_weight)}
        def l1_cost(z, acts, goal): return lcm.get_cost(l1_info(z, goal, acts.shape[1]), acts)                     # acts (b, s, SEGLEN, A) -> (b, s)
        @torch.no_grad()
        def l1_end(z, acts):                                                                                       # acts (b, SEGLEN, A) -> level-1 end state, its level-2 encoding
            pred = j1.rollout(l1_info(z, z[:, :1], 1), acts[:, None])["predicted_embed_0"]
            up = lcm._project_to_goal_space(pred, None, use_upper_space=True, dense=True, goal_level=2)[0]
            return pred[:, 0, SEGLEN].float(), up[:, 0, SEGLEN].float(), up[:, 0, 0].float()
        def l1_search(goal):
            gen1 = torch.Generator().manual_seed(SEED); init = mean.view(1, 1, 1, -1).expand(n, S1, SEGLEN, A).clone()
            init[:, 1:] += torch.randn(init[:, 1:].shape, generator=gen1) * std.view(1, 1, 1, -1)
            CH = max(1, CHUNK // S1); acts, costs, iters = [], [], []
            for i in range(0, n, CH):
                p = init[i:i + CH].clone().requires_grad_(True); o = torch.optim.AdamW([p], lr=LR); b_ = p.shape[0]; z, gl = z0[i:i + CH], goal[i:i + CH]
                best = torch.full((b_,), float("inf")); stalled = torch.zeros(b_); done = torch.zeros(b_, dtype=torch.bool); it = torch.zeros(b_)
                for s_ in range(STEPS):
                    c_ = l1_cost(z, p, gl); o.zero_grad(set_to_none=True); c_.sum().backward(); prev = p.detach().clone(); o.step()
                    with torch.no_grad():
                        if NOISE > 0: p.add_(torch.randn(p.shape, generator=gen1) * NOISE)
                        if clip is not None: p.copy_(torch.minimum(torch.maximum(p, clip[0]), clip[1]))
                        p[done] = prev[done]                                                                  # a start that already stopped keeps its actions
                        sc = c_.detach().min(1).values; imp = ~torch.isfinite(best) | ((best - sc) > REL * best.abs().clamp_min(1e-12))
                        best = torch.where(imp, sc, best); stalled = torch.where(imp, torch.zeros_like(stalled), stalled + 1); it += (~done).float()
                        done = done | ((stalled >= PATIENCE) & (s_ + 1 >= MIN_ITS))
                    if bool(done.all()): break
                with torch.no_grad(): cf = l1_cost(z, p, gl); bi = cf.argmin(1); r_ = torch.arange(b_)
                acts.append(p.detach()[r_, bi]); costs.append(cf[r_, bi]); iters.append(it)
            return torch.cat(acts), torch.cat(costs).float(), torch.cat(iters)
        # wiring checks: cached action embeddings from the raw blocks; the level-2 start state through the planner's projection
        with torch.no_grad():
            try: ae = j1.action_embed(j1.action_encoder(a_true)).float(); act_chk = float((ae - eaT[:, :SEGLEN]).norm() / eaT[:, :SEGLEN].norm())
            except Exception as ex: act_chk = float("nan"); print("action-embedding check failed:", repr(ex)[:200], flush=True)
            zt, ht, h0p = l1_end(z0, a_true); h0_chk = float((h0p - h0).norm() / h0.norm())
            c0_wp = ((h0 - w1) ** 2).sum(-1).clamp_min(1e-12); c0_tr = ((h0 - h1) ** 2).sum(-1).clamp_min(1e-12)
            c_ta = l1_cost(z0, a_true[:, None], h1)[:, 0].float(); assert torch.allclose(c_ta, ((ht - h1) ** 2).sum(-1), rtol=1e-3, atol=1e-6)
            z_true2 = zT[:, SEGLEN]; l1_err = (zt - z_true2).norm(dim=1) / (z_true2 - z0).norm(dim=1).clamp_min(1e-6)
        t1 = time.time(); a_wp, c_wp, it_wp = l1_search(w1); a_tr, c_tr, it_tr = l1_search(h1); t_l1 = time.time() - t1
        with torch.no_grad():
            _, e_wp, _ = l1_end(z0, a_wp); _, e_tr, _ = l1_end(z0, a_tr); dt = h1 - h0
            assert torch.allclose(c_wp, ((e_wp - w1) ** 2).sum(-1), rtol=1e-3, atol=1e-6)
            per = {"l1_cost_left": c_wp / c0_wp, "l1_cost_left_true": c_tr / c0_tr, "act_out_of_range": beyond(a_wp), "wp_dist_over_true": (w1 - h0).norm(dim=1) / dt.norm(dim=1).clamp_min(1e-6),
                   "true_act_cost_left": c_ta / c0_tr, "cos_ach_true": cos(e_wp - h0, dt, dim=-1),
                   "act_out_of_range_true_target": beyond(a_tr), "cos_ach_true_target": cos(e_tr - h0, dt, dim=-1), "cos_wp_true": cos(w1 - h0, dt, dim=-1), "cos_ach_wp": cos(e_wp - h0, w1 - h0, dim=-1),
                   "ach_dist_over_true": (e_wp - h0).norm(dim=1) / dt.norm(dim=1).clamp_min(1e-6), "true_act_l1_err_over_move": l1_err, "true_act_cos_l2": cos(ht - h0, dt, dim=-1),
                   "abs_cost_wp_final": c_wp, "abs_cost_wp_start": c0_wp, "abs_cost_true_final": c_tr, "abs_cost_true_start": c0_tr, "iters_wp": it_wp, "iters_true": it_tr, "top_cost_left": top_cost}
        r = {k: med(v) for k, v in per.items()}; r.update({k + "_mean": float(v.float().mean()) for k, v in per.items()})
        r.update(n=int(n), env=env, ckpt=ck, K=K, D=D, seg_len=SEGLEN, l1_samples=S1, l1_samples_config=S1_REAL, l1_steps=STEPS, l1_lr=LR, l1_prior=prior, factored=fact,
                 act_out_of_range_true_actions=float(beyond(a_true).mean()), check_action_embed_rel_err=act_chk, check_h0_rel_err=h0_chk, sec_top=t_top, sec_l1=t_l1)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".lock", "w") as lk:                                                                    # four environment jobs merge into one file
            fcntl.flock(lk, fcntl.LOCK_EX); rep = json.load(open(out)) if os.path.exists(out) else {}; rep[f"{env}/{arm}" + os.environ.get("L1R_TAG", "")] = r; json.dump(rep, open(out, "w"), indent=1)
        print(f"saved {env}/{arm}: l1_cost_left {r['l1_cost_left']:.4f} | l1_cost_left_true {r['l1_cost_left_true']:.4f} | act_out_of_range {r['act_out_of_range']:.4f} | wp_dist_over_true {r['wp_dist_over_true']:.3f} | "
              f"true_act_cost_left {r['true_act_cost_left']:.4f} | cos_ach_true {r['cos_ach_true']:.3f} || checks: action-embed rel err {act_chk:.4f}, h0 rel err {h0_chk:.5f}, l1 prior {prior}, "
              f"iters wp/true {r['iters_wp']:.0f}/{r['iters_true']:.0f}, top {t_top:.0f}s l1 {t_l1:.0f}s", flush=True)
    except Exception as ex:
        import traceback; print("ERR", arm, repr(ex)[:300], traceback.format_exc()[-1500:], flush=True)
print("done", flush=True)
