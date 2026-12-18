"""ID-WM planner (Sec 3.2, Alg. 1-2, Eqs. 5-6, Table 10), plugged into the H-JEPA evaluation harness as a solver.

One high-level plan = CEM over the noise sequence Z = (z_1..z_H_hi) (H_hi = 5), subgoals s_k = G(s_{k-1}, z_k) by deterministic DDIM,
cost  ||s_H_hi - s_g||_2 + alpha * mean_i max(0, |z_i| - tau)^p   (alpha = 2, tau = 2, p = 1; Sec 6.6: alpha > 0 "consistently yields
higher success rates"). Then, for i = 1..H_hi: low-level CEM over H_lo = 5 frameskipped actions to reach subgoal i from the CURRENT
observation (cost ||s_hat_{H_lo} - s_i||_2), execute all 5 (25 env steps), observe, next subgoal (Alg. 1). After the H_hi subgoals the
agent replans from its current state ("initiates a new MPC iteration"). Success is checked after each fully executed plan; an env that
is successful at a plan boundary stops planning (protocol_stop), which reproduces "the planner may stop, after each plan is fully
executed" and saves compute. The harness keeps its own per-step success flag; scripts/protocol_metrics.py reports both rules.

Harness contract (stable_worldmodel WorldModelPolicy): one solve() call per buffer refill; returns (B, H_lo, A) normalised action
blocks; the policy executes receding_horizon = H_lo blocks of action_block = 5 env steps each, so each call = one subgoal.

mode="flat": the paper's single-level DINO-WM baseline (Table 3 "DINO-WM"): low-level CEM straight to the goal with horizon flat_horizon,
execute receding_horizon blocks of it, replan. Paper-comparable row = Table 7's SL-WM setting (horizon 25, all 25 executed, 15 replans in
1875 env steps: flat_horizon=25 with plan_config.horizon = receding_horizon = 25); secondary row = horizon 5, execute 5, replan.
Flat cost = DINO-WM's planning objective (planning/objectives.py, objective_fn_last, plan_pusht.yaml alpha 1):
MSE(visual, last predicted frame vs goal) + alpha_proprio * MSE(proprio embedding of patch 0 vs encoded goal proprio). It is computed as the
squared L2 norm of a scaled concatenation, so CEM's ranking (all CEM uses) is exactly DINO-WM's. ID-WM's low level keeps the paper's
||s_hat_{H_lo} - s_i||_2 on the latent (Sec 3.1.2): a generated subgoal is an SD-VAE latent and has no proprio.
History bookkeeping: the low level's action history is the last two blocks the harness EXECUTED (min(receding_horizon, horizon) blocks per
call), not the last two planned blocks.
Attention kernels: the harness evaluates under sdpa_kernel(MATH); the solver re-enables the fused kernels for its own forward passes on
CUDA (numerically equivalent attention, faster)."""
import contextlib, json, os, time
import torch

from idwm.cem import cem
from idwm.common import LATENT_SCALE


def plan_high(high, s, g, H_hi=5, n_samples=300, topk=30, iters=30, var_scale=1.0, alpha=2.0, tau=2.0, p=1.0, max_batch=4096, generator=None, log=None):
    """s, g: (b, *shape) raw latents. Returns subgoals (b, H_hi, *shape), cost of the final mean (b,)."""
    shape = tuple(s.shape[1:]); b = s.shape[0]; dev = s.device

    def chain(s0, Z):                                     # s0 (M, *shape), Z (M, H_hi, *shape) -> (M, H_hi, *shape)
        cur, out = s0, []
        for k in range(H_hi):
            cur = high.step(cur, Z[:, k], max_batch=max_batch); out.append(cur)
        return torch.stack(out, 1)

    def cost(Z):                                          # (b, N, H_hi, *shape) -> (b, N)
        N = Z.shape[1]
        last = chain(s[:, None].expand(b, N, *shape).reshape(b * N, *shape), Z.reshape(b * N, H_hi, *shape))[:, -1]
        d = (last.reshape(b, N, -1) - g.reshape(b, 1, -1)).norm(dim=-1)
        reg = (Z.abs() - tau).clamp_min(0).pow(p).reshape(b, N, -1).mean(-1)
        return d + alpha * reg

    mu, c = cem(cost, (H_hi, *shape), b, n_samples, topk, iters, var_scale, dev, generator, log=log)
    return chain(s, mu), c


def plan_low(rollout_end, b, H_lo, A, target, n_samples=300, topk=30, iters=30, var_scale=1.0, box=None, generator=None, device="cpu", log=None):
    """rollout_end(X: (b, N, H_lo, A)) -> predicted latent after the last action (b, N, ...). Returns actions (b, H_lo, A), cost (b,)."""
    def cost(X):
        if box is not None: X = torch.maximum(torch.minimum(X, box[1]), box[0])
        end = rollout_end(X)
        return (end.reshape(b, X.shape[1], -1) - target.reshape(b, 1, -1)).norm(dim=-1)

    mu, c = cem(cost, (H_lo, A), b, n_samples, topk, iters, var_scale, device, generator, log=log)
    if box is not None: mu = torch.maximum(torch.minimum(mu, box[1]), box[0])
    return mu, c


class _Base:
    """State machine shared by the native solver and the H-JEPA-latent ablation."""

    def _init_common(self, r, device):
        self.r = r; self.dev = torch.device(device)
        self.mode = r.get("mode", "idwm"); self.H_hi = int(r.get("H_hi", 5)); self.H_lo = int(r.get("H_lo", 5))
        self.flat_h = int(r.get("flat_horizon", 5))
        self.cem_kw = dict(n_samples=int(r.get("n_samples", 300)), topk=int(r.get("topk", 30)), iters=int(r.get("iters", 30)), var_scale=float(r.get("var_scale", 1.0)))
        self.alpha, self.tau, self.p = float(r.get("alpha", 2.0)), float(r.get("tau", 2.0)), float(r.get("p", 1.0))
        self.protocol_stop = bool(r.get("protocol_stop", True)); self.max_batch = int(r.get("max_batch", 4096))
        self.amp = bool(r.get("amp", True)) and self.dev.type == "cuda"
        self.torch_gen = torch.Generator(device=self.dev); self.torch_gen.manual_seed(int(r.get("seed", 42)))
        self.solve_records = []; self.raw_success = None; self._st = None; self._n = None; self._A = None; self.exec_h = None
        self.alpha_proprio = float(r.get("alpha_proprio", 1.0))
        self.diag = r.get("diag") or os.environ.get("IDWM_DIAG")

    def _kernels(self):
        if self.dev.type != "cuda":
            return contextlib.nullcontext()
        from torch.nn.attention import sdpa_kernel, SDPBackend
        return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])

    # Solver protocol
    @property
    def action_dim(self): return self._A

    @property
    def n_envs(self): return self._n

    @property
    def horizon(self): return self.H_lo if self.mode == "idwm" else self.flat_h

    def __call__(self, info_dict, steps_taken=None, eval_budget=None, init_action=None):
        return self.solve(info_dict, init_action=init_action, steps_taken=steps_taken, eval_budget=eval_budget)

    def _reset(self, B, latent_shape):
        self._st = {"B": B, "k": 0, "done": torch.zeros(B, dtype=torch.bool, device=self.dev),
                    "sub": torch.zeros(B, self.H_hi, *latent_shape, device=self.dev), "past": torch.zeros(B, 2, self._A, device=self.dev), "plans": torch.zeros(B, dtype=torch.long)}

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.amp else torch.autocast("cpu", enabled=False)

    def _step(self, z_hist, s_g, steps_taken, low_end_fn, hist_act_len, flat_target=None):
        """z_hist (B, h, *shape) observed latents (last = now), s_g (B, *shape). low_end_fn(idx, z_hist_i, hist_act_i, X) -> end features.
        flat_target (B, F): the flat mode's cost target in low_end_fn's feature space (default: s_g)."""
        B = z_hist.shape[0]; st = self._st; t0 = time.time(); H = self.horizon
        boundary = self.mode == "flat" or st["k"] == 0
        if self.protocol_stop and boundary and steps_taken > 0 and self.raw_success is not None:
            st["done"] |= torch.as_tensor(self.raw_success, device=self.dev).bool().view(-1)[:B]
        idx = (~st["done"]).nonzero().squeeze(1)
        actions = torch.zeros(B, H, self._A, device=self.dev); rec = {"steps_taken": int(steps_taken), "k": int(st["k"]), "active": int(len(idx))}
        if len(idx):
            zc, g = z_hist[idx], s_g[idx]
            if self.mode == "idwm":
                if st["k"] == 0:
                    log = []
                    with self._autocast(), self._kernels():
                        sub, hc = plan_high(self.high, zc[:, -1], g, self.H_hi, alpha=self.alpha, tau=self.tau, p=self.p, max_batch=self.max_batch, generator=self.torch_gen, log=log, **self.cem_kw)
                    st["sub"][idx] = sub.float(); st["plans"][idx.cpu()] += 1
                    rec.update(hl_cost=hc.float().tolist(), hl_curve=log, sub_goal_dist=(sub[:, -1] - g).flatten(1).norm(dim=-1).float().tolist())
                target = st["sub"][idx, st["k"]]
            else:
                target = g if flat_target is None else flat_target[idx]
            ha = st["past"][idx, 2 - hist_act_len:] if hist_act_len > 0 else None
            log = []
            with self._autocast(), self._kernels():
                a, lc = plan_low(lambda X: low_end_fn(idx, zc, ha, X), len(idx), H, self._A, target, box=self.box, generator=self.torch_gen, device=self.dev, log=log, **self.cem_kw)
            actions[idx] = a.float()
            rec.update(ll_cost=lc.float().tolist(), ll_curve=log, now_goal_dist=(zc[:, -1] - g).flatten(1).norm(dim=-1).float().tolist(), now_target_dist=(zc[:, -1] - (target if flat_target is None else g)).flatten(1).norm(dim=-1).float().tolist())
        keep = min(H, int(self.exec_h)) if self.exec_h else H          # blocks the harness executes from this call
        st["past"] = torch.cat([st["past"], actions[:, :keep]], 1)[:, -2:].clone()
        if self.mode == "idwm": st["k"] = (st["k"] + 1) % self.H_hi
        rec["secs"] = round(time.time() - t0, 3); rec["done"] = st["done"].tolist(); rec["hl_plans"] = st["plans"].tolist()
        self.solve_records.append(rec)
        if self.diag:
            with open(self.diag, "a") as fh: fh.write(json.dumps(rec) + "\n")
        return {"actions": actions.detach().cpu()}


class IDWMSolver(_Base):
    """ID-WM-native: SD-VAE latents, CDiT high level, DINO-WM low level (with DINO-WM's proprio stream). cfg.solver.idwm holds the keys
    read in _init_common plus hl_ckpt, ll_ckpt, vae (SD-VAE folder), ll_hist (1 or 3 frames), clip_actions, alpha_proprio.
    Tests may inject high/low/encoder objects (and prop_stats=(mean, std))."""

    def __init__(self, idwm, high=None, low=None, encoder=None, prop_stats=None):
        from idwm.models import load_high, load_low
        r = dict(idwm); dev = r.get("device") or os.environ.get("HJEPA_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self._init_common(r, dev)
        self.high = high if high is not None else (load_high(r["hl_ckpt"], self.dev, int(r.get("ddim_steps", 25)))[0] if self.mode == "idwm" else None)
        self.prop_mean = self.prop_std = None
        if low is None:
            low, ck = load_low(r["ll_ckpt"], self.dev); self.act_mean, self.act_std = ck["act_mean"].float(), ck["act_std"].float()
            if ck.get("prop_mean") is not None:
                self.prop_mean, self.prop_std = ck["prop_mean"].float().to(self.dev), ck["prop_std"].float().to(self.dev)
        else:
            self.act_mean = self.act_std = None
            if prop_stats is not None:
                self.prop_mean, self.prop_std = (torch.as_tensor(x, dtype=torch.float32, device=self.dev) for x in prop_stats)
        self.low = low
        self.use_prop = bool(getattr(low, "Ep", 0))
        assert not self.use_prop or self.prop_mean is not None, "low level has a proprio stream but no proprio statistics"
        if encoder is None:
            from idwm.sdvae import load_sd_vae
            vae = load_sd_vae(r["vae"], self.dev); encoder = lambda x: vae.encode_mean(x) * LATENT_SCALE
        self.encoder = encoder; self.ll_hist = int(r.get("ll_hist", 3)); self.hist_stride = int(r.get("hist_stride_steps", 5)); self.box = None
        self._warned = False

    def configure(self, *, action_space, n_envs, config):
        self._n = int(n_envs); ab = int(getattr(config, "action_block", 1) if not hasattr(config, "level1") or config.level1 is None else config.level1.action_block)
        per_env = int(torch.tensor(action_space.shape[1:] if len(action_space.shape) > 1 else action_space.shape).prod())
        self._A = per_env * ab; self.exec_h = int(getattr(config, "receding_horizon", 0) or 0) or None
        assert self._A == self.low.cfg["action_dim"], f"env action block {self._A} != low-level action_dim {self.low.cfg['action_dim']}"
        if self.mode == "flat" and self.exec_h and self.exec_h != self.flat_h:
            print(f"IDWMSolver: flat_horizon {self.flat_h} but the harness executes {self.exec_h} blocks per call", flush=True)
        if self.r.get("clip_actions", False) and self.act_mean is not None:
            import numpy as np
            lo = torch.as_tensor(np.asarray(action_space.low).reshape(n_envs, -1)[0], dtype=torch.float32); hi = torch.as_tensor(np.asarray(action_space.high).reshape(n_envs, -1)[0], dtype=torch.float32)
            lo, hi = (lo - self.act_mean) / self.act_std, (hi - self.act_mean) / self.act_std
            self.box = (lo.repeat(ab).to(self.dev), hi.repeat(ab).to(self.dev))
        self._st = None

    @torch.no_grad()
    def encode(self, x):
        """x: (N, 3, 64, 64) in [-1, 1] -> (N, 4, 8, 8) scaled latents."""
        out = [self.encoder(x[i : i + 1024].to(self.dev).float()) for i in range(0, x.shape[0], 1024)]
        return torch.cat(out).float()

    def _norm_prop(self, p):
        return (torch.as_tensor(p, dtype=torch.float32, device=self.dev) - self.prop_mean) / self.prop_std

    def solve(self, info_dict, init_action=None, steps_taken=None, eval_budget=None):
        st = int(steps_taken or 0)
        px, gl = torch.as_tensor(info_dict["pixels"]), torch.as_tensor(info_dict["goal"])
        if px.ndim == 4: px = px[:, None]
        if gl.ndim == 5: gl = gl[:, -1]
        B, T = px.shape[:2]
        z = self.encode(px.reshape(B * T, *px.shape[2:])).reshape(B, T, *self.low.cfg["latent_shape"])
        s_g = self.encode(gl)
        if st == 0 or self._st is None or self._st["B"] != B: self._reset(B, tuple(z.shape[2:]))
        # proprio (DINO-WM): (B, T, 4) aligned with the pixel history; without a history axis only the current frame is usable
        prop = gprop = None; hmax = self.ll_hist
        if self.use_prop:
            if "proprio" not in info_dict:
                raise KeyError("the low level uses proprio (DINO-WM) but info_dict has no 'proprio'")
            prop = self._norm_prop(info_dict["proprio"])
            if prop.ndim == 2: prop = prop[:, None]
            if prop.shape[1] != T:
                if not self._warned: print(f"IDWMSolver: proprio history {tuple(prop.shape)} != pixel history {T}: planning from the current frame only", flush=True); self._warned = True
                prop = prop[:, -1:]; hmax = 1
            if self.mode == "flat":
                gp = info_dict.get("goal_proprio")
                if gp is None: raise KeyError("flat mode with proprio needs info_dict['goal_proprio']")
                gprop = self._norm_prop(gp)
                if gprop.ndim == 3: gprop = gprop[:, -1]
        # history frames are at env steps st - (T-1-j)*stride; frames before step 0 are the wrapper's padding: drop them (DINO-WM starts
        # planning from the frames it has); keep at most ll_hist frames
        valid = [j for j in range(T) if st - (T - 1 - j) * self.hist_stride >= 0]
        z = z[:, valid[0]:][:, -min(self.ll_hist, hmax):]
        h = z.shape[1]
        if prop is not None: prop = prop[:, -h:]
        P, C = self.low.P, self.low.C
        flat_cost = self.mode == "flat" and self.use_prop and self.alpha_proprio > 0
        n_vis = P * C; n_p = getattr(self.low, "Ep", 0)

        def low_end(idx, zc, ha, X):
            b, N = X.shape[:2]
            hv = self.low.patches(zc)[:, None].expand(b, N, h, P, C).reshape(b * N, h, P, C)
            hav = ha[:, None].expand(b, N, *ha.shape[1:]).reshape(b * N, *ha.shape[1:]) if ha is not None else None
            hp = prop[idx][:, None].expand(b, N, *prop.shape[1:]).reshape(b * N, *prop.shape[1:]) if prop is not None else None
            Xf = X.reshape(b * N, X.shape[2], X.shape[3]); outs = []
            for i in range(0, b * N, self.max_batch):
                sl = slice(i, i + self.max_batch)
                lat, pe = self.low.rollout(hv[sl], None if hav is None else hav[sl], Xf[sl], None if hp is None else hp[sl], return_proprio=True)
                v = lat[:, -1].float().transpose(1, 2).reshape(lat.shape[0], -1)       # (n, C*P) = (C, H, W) flattening
                if flat_cost:                                                        # DINO-WM objective as a scaled concatenation
                    v = torch.cat([v / n_vis ** 0.5, pe[:, -1].float() * (self.alpha_proprio / n_p) ** 0.5], -1)
                outs.append(v)
            return torch.cat(outs).reshape(b, N, -1)

        flat_target = None
        if flat_cost:
            with torch.no_grad():
                ge = self.low.embed_proprio(gprop[:, None])[:, 0].float()             # encoded goal proprio (DINO-WM z_obs_g)
            flat_target = torch.cat([s_g.reshape(B, -1) / n_vis ** 0.5, ge * (self.alpha_proprio / n_p) ** 0.5], -1)
        with torch.no_grad():
            return self._step(z, s_g, st, low_end, h - 1, flat_target=flat_target)
