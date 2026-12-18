"""Checkpoint helpers. A high-level checkpoint holds the CDiT config + EMA weights + diffusion steps + latent normalisation;
a low-level checkpoint holds the LowLevelWM config + weights + the action statistics it was trained with."""
import torch
from idwm.cdit import CDiT
from idwm.diffusion import Diffusion
from idwm.dinowm import LowLevelWM


class HighLevel(torch.nn.Module):
    """G_theta(s_t, z): deterministic DDIM from x_K = z conditioned on s_t and Delta (Eq. 3). Works in normalised latent units
    (x_norm = (x - mean) / std; identity for SD-VAE latents, which are already scaled by 0.18215)."""

    def __init__(self, net, diffusion, delta, mean=None, std=None):
        super().__init__()
        self.net, self.diff, self.delta = net, diffusion, int(delta)
        shape = net.cfg["latent_shape"]
        self.register_buffer("mean", torch.zeros(shape) if mean is None else mean.reshape(shape).float())
        self.register_buffer("std", torch.ones(shape) if std is None else std.reshape(shape).float())

    def norm(self, x):
        return (x - self.mean) / self.std

    def unnorm(self, x):
        return x * self.std + self.mean

    @torch.no_grad()
    def step(self, s, z, max_batch=4096):
        """s: (B, *shape) raw latents, z: (B, *shape) noise -> next subgoal (B, *shape) raw."""
        out = []
        for i in range(0, s.shape[0], max_batch):
            si, zi = self.norm(s[i : i + max_batch]), z[i : i + max_batch]
            kv = self.net.embed_context(si); d = torch.full((si.shape[0],), self.delta, device=si.device, dtype=torch.long)
            out.append(self.unnorm(self.diff.ddim(lambda x, t: self.net(x, t, kv, d), zi)))
        return torch.cat(out)


def load_high(path, device, ddim_steps=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = CDiT(**ck["cdit_cfg"]); net.load_state_dict(ck["ema"] if ck.get("ema") is not None else ck["model"])
    diff = Diffusion(ck["num_timesteps"], ddim_steps or ck.get("ddim_steps", 25))
    return HighLevel(net, diff, ck["delta"], ck.get("mean"), ck.get("std")).to(device).eval(), ck


def load_low(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = LowLevelWM(**ck["cfg"]); m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck
