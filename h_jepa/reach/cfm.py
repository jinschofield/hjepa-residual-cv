"""Conditional flow matching over latent tokens. CondFlow maps standard Gaussian noise to `n_out` target tokens given conditioning
tokens, with a transformer velocity field v_theta(x_tau, tau, cond); training = rectified-flow MSE, sampling = Euler with `nfe` steps.
Latents are standardised per dimension (mean/std from the training cache) inside the model, so callers pass raw cache latents."""
import math, torch, torch.nn as nn, torch.nn.functional as F

class CondFlow(nn.Module):
    def __init__(self, D, n_cond, n_out, width=512, depth=4, heads=8, n_delta=0, mean=None, std=None):
        super().__init__()
        self.D, self.n_cond, self.n_out, self.n_delta = D, n_cond, n_out, n_delta
        self.register_buffer("mean", torch.zeros(D) if mean is None else mean.clone()); self.register_buffer("std", torch.ones(D) if std is None else std.clone())
        self.in_cond = nn.Linear(D, width); self.in_x = nn.Linear(D, width)
        self.pos = nn.Parameter(torch.zeros(1, n_cond + n_out + (1 if n_delta else 0), width)); nn.init.normal_(self.pos, std=0.02)
        self.time = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        if n_delta: self.delta_emb = nn.Embedding(n_delta + 1, width)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, depth); self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D))

    def _temb(self, tau):
        half = 64; freqs = torch.exp(-math.log(10000) * torch.arange(half, device=tau.device) / half)
        a = tau[:, None].float() * freqs[None] * 1000; return self.time(torch.cat([a.sin(), a.cos()], -1))

    def norm(self, z): return (z - self.mean) / self.std
    def denorm(self, z): return z * self.std + self.mean

    def velocity(self, x, tau, cond, delta=None):
        """x (B, n_out, D) normalised noised targets; tau (B,); cond (B, n_cond, D) normalised; delta (B,) ints or None -> v (B, n_out, D)."""
        toks = [self.in_cond(cond)]
        if self.n_delta: toks.append(self.delta_emb(delta)[:, None])
        toks.append(self.in_x(x) + self._temb(tau)[:, None])
        h = torch.cat(toks, 1) + self.pos[:, : sum(t.shape[1] for t in toks)]
        return self.out(self.blocks(h))[:, -self.n_out :]

    def loss(self, target, cond, delta=None):
        z1 = self.norm(target); c = self.norm(cond); B = z1.shape[0]
        tau = torch.rand(B, device=z1.device); eps = torch.randn_like(z1)
        x = (1 - tau)[:, None, None] * eps + tau[:, None, None] * z1
        return F.mse_loss(self.velocity(x, tau, c, delta), z1 - eps)

    def sample(self, cond, n, nfe=10, delta=None, generator=None):
        """differentiable w.r.t. cond (callers wrap in no_grad when they do not need gradients)"""
        """-> (B, n, n_out, D) raw-scale samples."""
        B = cond.shape[0]; c = self.norm(cond).repeat_interleave(n, 0); d = None if delta is None else delta.repeat_interleave(n, 0)
        x = torch.randn(B * n, self.n_out, self.D, device=cond.device, generator=generator)
        for i in range(nfe):
            tau = torch.full((B * n,), i / nfe, device=cond.device); x = x + self.velocity(x, tau, c, d) / nfe
        return self.denorm(x).view(B, n, self.n_out, self.D)
