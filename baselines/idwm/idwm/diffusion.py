"""DDPM training objective and deterministic DDIM sampling (ID-WM Sec 3.1.1, Eqs. 2-3).

Schedule: the paper names "a variance schedule beta_1..beta_K" without its type. We follow the cited backbone's code base (NWM, built on
DiT/improved-DDPM): the "linear" schedule rescaled to K steps, beta in [1e-4, 0.02] * 1000/K. K = 250 for vision (Sec 6.7: "vision-based
experiments train with 250 steps and use 25 DDIM steps at inference"), 50 for state-based (Table 9).
DDIM timesteps: DiT's space_timesteps("ddimN") (evenly strided, e.g. 0,10,...,240 for N=25 of K=250); eta = 0, so the map z -> subgoal
is deterministic, z being the initial noise x_K (Sec 3.1.1: "z_t ... the initial noise vector x_K used for sampling the next subgoal")."""
import numpy as np
import torch


class Diffusion:
    def __init__(self, num_timesteps=250, ddim_steps=25):
        K = int(num_timesteps); s = 1000.0 / K
        betas = np.linspace(s * 1e-4, s * 0.02, K, dtype=np.float64)
        self.K = K; self.betas = betas
        self.alphas_cumprod = np.cumprod(1.0 - betas)
        self.set_ddim(ddim_steps)

    def set_ddim(self, n):
        self.ddim_steps = int(n); self.ddim_t = ddim_timesteps(self.K, int(n))

    # ---------------------------------------------------------------- training
    def q_sample(self, x0, t, eps):
        a = torch.as_tensor(self.alphas_cumprod, device=x0.device, dtype=torch.float32)[t]
        a = a.view(-1, *([1] * (x0.ndim - 1)))
        return a.sqrt() * x0 + (1 - a).sqrt() * eps

    def loss(self, model_fn, x0, generator=None):
        """Eq. 2: E ||eps - eps_theta(x_j, j, s_t)||^2 with j uniform over the K training steps. model_fn(x_t, t) -> eps."""
        B = x0.shape[0]
        t = torch.randint(0, self.K, (B,), device=x0.device, generator=generator)
        eps = torch.randn(x0.shape, device=x0.device, generator=generator, dtype=x0.dtype)
        return ((model_fn(self.q_sample(x0, t, eps), t) - eps) ** 2).mean()

    # ---------------------------------------------------------------- sampling
    @torch.no_grad()
    def ddim(self, model_fn, z):
        """Deterministic DDIM (eta=0) from x_K := z. model_fn(x, t_long_tensor) -> eps. Returns x_0."""
        x = z
        ts = self.ddim_t[::-1]
        for i, t in enumerate(ts):
            a_t = float(self.alphas_cumprod[t]); a_prev = float(self.alphas_cumprod[ts[i + 1]]) if i + 1 < len(ts) else 1.0
            tt = torch.full((x.shape[0],), int(t), device=x.device, dtype=torch.long)
            eps = model_fn(x, tt).float()
            x0 = (x - (1 - a_t) ** 0.5 * eps) / a_t ** 0.5
            x = a_prev ** 0.5 * x0 + (1 - a_prev) ** 0.5 * eps
        return x


def ddim_timesteps(K, n):
    """DiT/improved-DDPM space_timesteps(K, "ddim<n>"): the stride i with len(range(0, K, i)) == n."""
    if n >= K:
        return list(range(K))
    for i in range(1, K):
        if len(range(0, K, i)) == n:
            return list(range(0, K, i))
    raise ValueError(f"cannot create exactly {n} steps with an integer stride from {K}")
