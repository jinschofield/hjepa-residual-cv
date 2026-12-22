"""Dec 22: Skill-JEPA at the top level of H-JEPA (Coddou et al. 2026, arXiv 2611.26825, Eq. 2-4 and Section 3.2), a baseline for the CV report.

The top-level action encoder becomes a conditional VAE.  For a segment with pooled code u = action_encoder(segment) and the top-level
state z_t at the start of the segment:
    posterior   q(l | segment, z_t) = N(mu, diag sigma^2),  (mu, log sigma^2) = post([u, z_t])
    prior       p(l) = N(0, I)                                     (the same in every state, as in the paper)
    decoder     ahat(l, z_t) = dec([l, z_t])                       reconstructs the encoder's input segment (standardized per dimension)
    L_rec = mean squared error over the valid entries of the segment,  L_KL = KL(q || p) summed over the latent dimensions, mean over segments.
In training the predictor consumes the sampled l; otherwise l = mu.  train_l3.py adds L_rec + beta * L_KL to the base loss (--skill_vae_beta).
Hooks (all opt-in, default behavior unchanged):
    models/jepa.py  segment_states_and_actions : latent = jepa.skill_vae(latent, h[:, :n], chunks, valid)   when the level has a skill_vae
    train_l3.py     --skill_vae_beta           : attach(), the two loss terms, and posterior means into the stored set
    hierarchical_solver.py  get_latent_action_queue : when the level has skill_prior_start, the planner's start statistics are those of N(0, I)
"""
import torch
from torch import nn


class SkillVAE(nn.Module):
    def __init__(self, latent_dim, state_dim, seg_dim, beta, hidden=256):
        super().__init__()
        self.latent_dim, self.state_dim, self.seg_dim, self.beta = int(latent_dim), int(state_dim), int(seg_dim), float(beta)
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, o))
        self.post = mlp(self.latent_dim + self.state_dim, 2 * self.latent_dim)
        self.dec = mlp(self.latent_dim + self.state_dim, self.seg_dim)
        self.register_buffer("seg_mu", torch.zeros(self.seg_dim)); self.register_buffer("seg_sd", torch.ones(self.seg_dim))
        self.register_buffer("seg_set", torch.zeros((), dtype=torch.bool))                # the standardization of the decoder target is fixed from the first training batch
        self.last = {}

    def __getstate__(self):                                                                  # the last-step tensors are not part of the saved object
        d = self.__dict__.copy(); d["last"] = {}; return d

    def forward(self, u, z, chunks, valid):
        """u (B, n, latent): pooled code of each segment; z (B, n, D): top-level state at the start of each segment;
        chunks (B, n, d_max, Da): the encoder's input segment, zero where not valid; valid (B, n, d_max) bool.  Returns l (B, n, latent)."""
        B, n = u.shape[:2]
        with torch.autocast(device_type=u.device.type, enabled=False):
            zf = z.float(); mu, logvar = self.post(torch.cat([u.float(), zf], -1)).chunk(2, -1); logvar = logvar.clamp(-10.0, 5.0)
            l = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
            out = {"mu": mu.detach(), "kl": 0.5 * (mu ** 2 + logvar.exp() - 1.0 - logvar).sum(-1).mean()}
            if chunks.shape[2] * chunks.shape[3] == self.seg_dim:
                tgt = chunks.reshape(B, n, -1).float(); m = valid[..., None].expand_as(chunks).reshape(B, n, -1).float(); cnt = m.sum((0, 1)).clamp_min(1.0)
                if self.training and not bool(self.seg_set):
                    with torch.no_grad():
                        mean = (tgt * m).sum((0, 1)) / cnt; sd = ((((tgt - mean) ** 2) * m).sum((0, 1)) / cnt).sqrt().clamp_min(1e-3)
                        self.seg_mu.copy_(mean); self.seg_sd.copy_(sd); self.seg_set.fill_(True)
                    print(f"skill VAE: decoder target standardized from the first batch (segment width {self.seg_dim}, mean |mu| {float(mean.abs().mean()):.4f}, mean sd {float(sd.mean()):.4f})", flush=True)
                rec = self.dec(torch.cat([l, zf], -1))
                out["rec"] = ((((rec - (tgt - self.seg_mu) / self.seg_sd) ** 2) * m).sum() / m.sum().clamp_min(1.0))
            self.last = out
        return l.to(u.dtype)


def attach(jepa, latent_dim, state_dim, d_max, lower_action_dim, beta, device):
    """Give the trained level its skill VAE (before the optimizer and the resume are built) and mark the planner's start as the prior."""
    jepa.skill_vae = SkillVAE(latent_dim, state_dim, int(d_max) * int(lower_action_dim), beta).to(device)
    jepa.skill_prior_start = True                                                           # saved with the object; read by the planner wrapper (hierarchical_solver.py)
    print(f"skill VAE on: latent {latent_dim}, state {state_dim}, segment {d_max} x {lower_action_dim}, beta {beta} (KL summed over the latent dimensions); "
          f"prior N(0, I); the planner starts from the prior", flush=True)


def prior_set(wrapper):
    """Two points whose per-dimension mean is 0 and whose standard deviation (unbiased=False) is 1: the planner's start statistics under the prior N(0, I)."""
    q = wrapper.model.get_latent_action_queue()
    d = int(q.shape[-1]) if torch.is_tensor(q) and q.numel() > 0 else int(wrapper.model.skill_vae.latent_dim)
    out = torch.stack([-torch.ones(d), torch.ones(d)])
    if not getattr(wrapper, "_skill_said", False):
        wrapper._skill_said = True
        _sig = _clip_sigma()                                                                    # opt-in, prior-box check only: set by the evaluation override +solver.solvers.level2.action_clip_sigma=<value>
        if _sig is not None: return _say_prior_box(wrapper, q, out, _sig)                       # the primary evaluation has no such override and never takes this branch
        if torch.is_tensor(q) and q.numel() > 0:
            qf = q.detach().float(); lo, hi = torch.quantile(qf, 0.02, dim=0), torch.quantile(qf, 0.98, dim=0); f = lambda v: "[" + " ".join(f"{float(x):.3f}" for x in v) + "]"
            print(f"skill prior start: level {wrapper.level} planner starts from N(0, I) (mean 0, std 1 per dimension) in place of the stored set's mean {f(qf.mean(0))} std {f(qf.std(0))}; "
                  f"clip box from {qf.shape[0]} stored posterior means: 2% {f(lo)} 98% {f(hi)}", flush=True)
        else: print(f"skill prior start: level {wrapper.level} planner starts from N(0, I); no stored set", flush=True)
    return out


def _clip_sigma():
    """action_clip_sigma of the solver that asks for the start statistics.  None when it is not set (the primary evaluation) or when it cannot be read."""
    try:
        import sys
        f = sys._getframe(1)
        while f is not None:
            if f.f_code.co_name == "_get_action_prior_stats": return getattr(f.f_locals.get("self"), "action_clip_sigma", None)
            f = f.f_back
    except Exception: pass
    return None


def _say_prior_box(wrapper, q, out, sig):
    """Report line of the prior-box check (evaluation override +solver.solvers.level2.action_clip_sigma=2.054; no other switch).  With that key the planner takes its
    box as mean -/+ action_clip_sigma * std of the start statistics that prior_set returns (stable_worldmodel/solver/gd.py, _get_action_clip_bounds), so the box is the
    2nd to 98th percentile range of the prior N(0, I) and the stored posterior means are not used.  The line repeats that formula on the returned set.  Returns out."""
    try:
        sig = float(sig); mean, std = out.mean(0), out.std(0, unbiased=False); f = lambda v: "[" + " ".join(f"{float(x):.3f}" for x in v) + "]"
        msg = (f"skill prior start: level {wrapper.level} planner starts from N(0, I) (mean 0, std 1 per dimension); PRIOR-BOX CHECK: action_clip_sigma {sig:g}, "
               f"clip box of the prior: lower {f(mean - sig * std)} upper {f(mean + sig * std)}")
        if torch.is_tensor(q) and q.numel() > 0:
            qf = q.detach().float().cpu()
            msg += (f"; the {qf.shape[0]} stored posterior means are not used (their 2% {f(torch.quantile(qf, 0.02, dim=0))} 98% {f(torch.quantile(qf, 0.98, dim=0))}, "
                    f"mean {f(qf.mean(0))} std {f(qf.std(0))})")
        print(msg, flush=True)
    except Exception as e: print(f"skill prior start: level {wrapper.level} planner starts from N(0, I); PRIOR-BOX CHECK (the report line failed: {e!r})", flush=True)
    return out
