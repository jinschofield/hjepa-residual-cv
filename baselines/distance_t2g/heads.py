"""Dec 11: learned goal-distance heads on frozen H-JEPA level-2 latents (adapted to H-JEPA latents; see DESIGN.md).

Three heads, each with .distance(s, g) -> (...,) >= 0 on RAW level-2 latents (the head standardises with the training mean/sd it stores):
  crl  : Eysenbach et al. 2022, contrastive RL (NCE-binary). Critic f(s, g) = phi(s)^T psi(g), state-only (no action). Distance read-out
         D = softplus(-f) = -log sigmoid(f) = -log of the critic's "g is a future of s" probability.
  qrl  : Wang et al. 2023, quasimetric RL. d(s, g) = IQE-maxmean(proj(enc(s)), proj(enc(g))), units = macro-steps (step cost 1).
  hilp : Park et al. 2024, Hilbert representations. d(s, g) = ||phi(s) - phi(g)|| (first phi of the two-phi ensemble, as the official code).
  t2g  : Yu & Ye 2026, Time-to-Goal (arXiv 2611.05847). d(a, b) = alpha * max(||f(a) - f(b)||_2, 1e-6), f = MLP (256 LN GELU, 256 LN GELU) -> 256,
         alpha = softplus(raw), init 1 (Eq. 9). Margin-ranking loss on within-clip triples, margin 1 (Eq. 12). Symmetric metric.
         (Dec 13 copy in baselines/distance_t2g; the other three heads are unchanged from the Dec 13 snapshot.)
Torch only; no H-JEPA import, so the planner hook can load this file by path (DISTCOST_LIB)."""
import copy, math
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(din, hidden, dout, act="relu", layernorm=False):
    A = {"relu": nn.ReLU, "gelu": nn.GELU}[act]; layers, d = [], din
    for h in hidden:
        layers += [nn.Linear(d, h), A()] + ([nn.LayerNorm(h)] if layernorm else []); d = h
    layers.append(nn.Linear(d, dout)); return nn.Sequential(*layers)


def iqe_maxmean(x, y, dim_per_component, raw_alpha):
    """Interval quasimetric embedding (Wang & Isola 2022, Sec. 4), maxmean reduction.
    x, y (..., k*l) -> (...,). Component i: Lebesgue measure of the union over j of [x_ij, max(x_ij, y_ij)].
    Reduction alpha * max_i d_i + (1 - alpha) * mean_i d_i, alpha = sigmoid(raw_alpha)."""
    shp = torch.broadcast_shapes(x.shape, y.shape); x, y = x.expand(shp), y.expand(shp)
    k = shp[-1] // dim_per_component
    a = x.reshape(*shp[:-1], k, dim_per_component); b = torch.maximum(a, y.reshape(*shp[:-1], k, dim_per_component))
    a_s, order = a.sort(dim=-1); b_s = b.gather(-1, order)                                         # intervals sorted by left end
    run = torch.cummax(b_s, dim=-1).values                                                          # right end reached so far (incl. j)
    prev = torch.cat([torch.full_like(run[..., :1], -float("inf")), run[..., :-1]], -1)            # right end reached before j
    d = torch.relu(b_s - torch.maximum(a_s, prev)).sum(-1)                                          # new length each interval adds
    alpha = torch.sigmoid(raw_alpha)
    return alpha * d.max(-1).values + (1 - alpha) * d.mean(-1)


class _Base(nn.Module):
    kind = "base"

    def __init__(self, din):
        super().__init__(); self.register_buffer("mu", torch.zeros(din)); self.register_buffer("sd", torch.ones(din))

    def norm(self, h):
        return (h.float() - self.mu) / self.sd


class CRLHead(_Base):
    """Paper offline setting (App. E): phi, psi = MLP (1024, 1024) ReLU -> 16, inner-product critic, NCE-binary on in-batch negatives."""
    kind = "crl"

    def __init__(self, din, hidden=(1024, 1024), rep=16):
        super().__init__(din); self.phi = mlp(din, hidden, rep); self.psi = mlp(din, hidden, rep)

    def logits(self, s, g):                                                     # (B, D), (B, D) -> (B, B) all pairs
        return self.phi(self.norm(s)) @ self.psi(self.norm(g)).T

    def critic(self, s, g):                                                     # broadcast pairs -> (...,)
        return (self.phi(self.norm(s)) * self.psi(self.norm(g))).sum(-1)

    def distance(self, s, g):
        return F.softplus(-self.critic(s, g))

    def loss(self, s, g_pos, **_):
        L = self.logits(s, g_pos); I = torch.eye(L.shape[0], device=L.device)
        loss = F.binary_cross_entropy_with_logits(L, I)                                             # Alg. 1 / contrastive_learning.py: mean of sigmoid BCE over all B x B, labels = eye
        with torch.no_grad(): acc = (L.argmax(-1) == torch.arange(L.shape[0], device=L.device)).float().mean()
        return loss, {"nce": float(loss), "acc_top1": float(acc), "logit_pos": float(L.diag().mean()), "logit_neg": float((L.sum() - L.diag().sum()) / (L.numel() - L.shape[0]))}


class QRLHead(_Base):
    """Code-default (online) sizes: enc MLP (512, 512) -> 128, projector (512,) -> 2048, IQE 64 components x 32. No transition model T,
    no policy (only V = -d is needed for a goal score). Lagrange multiplier through softplus, init 0.01, eps 0.25, step cost 1."""
    kind = "qrl"

    def __init__(self, din, hidden=(512, 512), latent=128, proj_hidden=(512,), qdim=2048, dim_per_component=32,
                 eps=0.25, step_cost=1.0, sp_offset=15.0, sp_beta=0.1, init_lagrange=0.01):
        super().__init__(din); self.enc = mlp(din, hidden, latent); self.proj = mlp(latent, proj_hidden, qdim)
        self.dpc = dim_per_component; self.raw_alpha = nn.Parameter(torch.tensor(-1.0))
        self.raw_lagrange = nn.Parameter(torch.tensor(math.log(math.expm1(init_lagrange))))          # softplus(raw) = init
        self.eps, self.step_cost, self.sp_offset, self.sp_beta = eps, step_cost, sp_offset, sp_beta

    def embed(self, h):
        return self.proj(self.enc(self.norm(h)))

    def distance(self, s, g):
        return iqe_maxmean(self.embed(s), self.embed(g), self.dpc, self.raw_alpha)

    def critic_params(self):
        return [p for n, p in self.named_parameters() if n != "raw_lagrange"]

    def loss(self, s, s_next, g_rand, **_):
        zs, zn, zg = self.embed(s), self.embed(s_next), self.embed(g_rand)
        d_glob = iqe_maxmean(zs, zg, self.dpc, self.raw_alpha)
        glob = F.softplus(self.sp_offset - d_glob, beta=self.sp_beta).mean()                     # minimise softplus = maximise phi(d)
        d_loc = iqe_maxmean(zs, zn, self.dpc, self.raw_alpha)
        sq_dev = (d_loc - self.step_cost).relu().square().mean()
        lam = F.softplus(self.raw_lagrange)
        # critic sees lam fixed; lam ascends on (sq_dev - eps^2) (the official code's grad_mul(-1) on lam)
        loss = glob + lam.detach() * sq_dev - lam * (sq_dev.detach() - self.eps ** 2)
        return loss, {"global": float(glob), "d_rand": float(d_glob.mean()), "d_step": float(d_loc.mean()), "sq_dev": float(sq_dev), "lagrange": float(lam)}


class HILPHead(_Base):
    """GCRL setting (Table 6 / hilp_gcrl code): two phi = MLP (512, 512, 512) GELU + LayerNorm -> 32, EMA targets 0.005,
    expectile 0.95, gamma 0.99, reward -1 except at the goal, min/mean target trick of the code."""
    kind = "hilp"

    def __init__(self, din, hidden=(512, 512, 512), rep=32, gamma=0.99, expectile=0.95, ema=0.005):
        super().__init__(din)
        self.phi1 = mlp(din, hidden, rep, act="gelu", layernorm=True); self.phi2 = mlp(din, hidden, rep, act="gelu", layernorm=True)
        self.t_phi1 = copy.deepcopy(self.phi1).requires_grad_(False); self.t_phi2 = copy.deepcopy(self.phi2).requires_grad_(False)
        self.gamma, self.expectile, self.ema = gamma, expectile, ema

    @staticmethod
    def _d(phi, s, g):
        return torch.sqrt(torch.clamp(((phi(s) - phi(g)) ** 2).sum(-1), min=1e-6))

    def distance(self, s, g):
        return self._d(self.phi1, self.norm(s), self.norm(g))

    def critic_params(self):
        return list(self.phi1.parameters()) + list(self.phi2.parameters())

    @torch.no_grad()
    def update_target(self):
        for t, o in ((self.t_phi1, self.phi1), (self.t_phi2, self.phi2)):
            for pt, po in zip(t.parameters(), o.parameters()): pt.mul_(1 - self.ema).add_(po, alpha=self.ema)

    def loss(self, s, s_next, g, success, **_):
        s, sn, g = self.norm(s), self.norm(s_next), self.norm(g)
        r = success.float() - 1.0; mask = 1.0 - success.float()
        with torch.no_grad():
            nv1, nv2 = -self._d(self.t_phi1, sn, g), -self._d(self.t_phi2, sn, g)
            v1t, v2t = -self._d(self.t_phi1, s, g), -self._d(self.t_phi2, s, g)
            adv = r + self.gamma * mask * torch.minimum(nv1, nv2) - (v1t + v2t) / 2
            q1, q2 = r + self.gamma * mask * nv1, r + self.gamma * mask * nv2
        v1, v2 = -self._d(self.phi1, s, g), -self._d(self.phi2, s, g)
        w = torch.where(adv >= 0, self.expectile, 1 - self.expectile)
        loss = (w * (q1 - v1) ** 2).mean() + (w * (q2 - v2) ** 2).mean()
        return loss, {"value_loss": float(loss), "v_mean": float(v1.mean()), "v_min": float(v1.min()), "adv_pos": float((adv >= 0).float().mean())}


class T2GHead(_Base):
    """T2G (arXiv 2611.05847, Sec. 3/4, App.): f_theta = two hidden blocks [Linear(256), LayerNorm, GELU] + Linear -> 256, dropout 0;
    d = alpha * ||f(a) - f(b)||_2 with alpha = softplus(raw_alpha) initialised to 1 and the norm lower-bounded by 1e-6 before scaling.
    Loss: E[max(0, m + d(z_t, z_{t+k}) - d(z_t, z_{t+k+Delta}))], m = 1.  Adaptation: inputs are standardised with the training mean/sd
    (as every head here); the paper feeds raw LeWM latents (SIGReg-regularised, already roughly standard)."""
    kind = "t2g"

    def __init__(self, din, hidden=(256, 256), out=256, margin=1.0, eps=1e-6):
        super().__init__(din)
        layers, d = [], din
        for h in hidden: layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]; d = h
        layers.append(nn.Linear(d, out)); self.f = nn.Sequential(*layers)
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))                     # softplus(raw) = 1
        self.margin, self.eps = margin, eps

    def alpha(self):
        return F.softplus(self.raw_alpha)

    def distance(self, s, g):
        diff = self.f(self.norm(s)) - self.f(self.norm(g))
        return self.alpha() * torch.sqrt(torch.clamp((diff ** 2).sum(-1), min=self.eps ** 2))

    def loss(self, a, near, far, **_):
        fa, fn, ff = self.f(self.norm(a)), self.f(self.norm(near)), self.f(self.norm(far)); al = self.alpha()
        dn = al * torch.sqrt(torch.clamp(((fa - fn) ** 2).sum(-1), min=self.eps ** 2))
        df = al * torch.sqrt(torch.clamp(((fa - ff) ** 2).sum(-1), min=self.eps ** 2))
        loss = torch.relu(self.margin + dn - df).mean()
        return loss, {"rank": float(loss), "d_near": float(dn.mean()), "d_far": float(df.mean()), "order_acc": float((dn < df).float().mean()),
                      "alpha": float(al)}


KINDS = {"crl": CRLHead, "qrl": QRLHead, "hilp": HILPHead, "t2g": T2GHead}


def build_head(kind, din, cfg=None):
    return KINDS[kind](din, **(cfg or {}))


def load_head(path, kind=None, device="cpu"):
    """Head checkpoint (train_heads.py) -> eval-mode head with frozen parameters (gradients still flow to the inputs)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert kind is None or ck["kind"] == kind, f"DISTCOST_KIND={kind} but {path} holds a {ck['kind']} head"
    h = build_head(ck["kind"], ck["din"], ck["head_cfg"]); h.load_state_dict(ck["state_dict"])
    return h.to(device).eval().requires_grad_(False), ck
