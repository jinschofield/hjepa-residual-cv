"""Minimal Stable Diffusion VAE (diffusers AutoencoderKL layout, config of stabilityai/sd-vae-ft-ema) in plain torch.

Module names mirror diffusers exactly, so the released `diffusion_pytorch_model.safetensors` loads with strict=True (old checkpoints'
attention names query/key/value/proj_attn are renamed to to_q/to_k/to_v/to_out.0). No diffusers dependency: the Bursting environment
lacks it and we do not modify that environment. Encoder and decoder are both implemented so the smoke job can check reconstructions.
Latent = posterior mean * 0.18215 (deterministic; see DESIGN.md)."""
import json, os
import torch
import torch.nn as nn
import torch.nn.functional as F

SD_VAE_CONFIG = dict(block_out_channels=(128, 256, 512, 512), layers_per_block=2, latent_channels=4, norm_num_groups=32, in_channels=3, out_channels=3)


class ResnetBlock2D(nn.Module):
    def __init__(self, cin, cout, groups, eps=1e-6):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, cin, eps=eps); self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, cout, eps=eps); self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x))); h = self.conv2(F.silu(self.norm2(h)))
        return (self.conv_shortcut(x) if self.conv_shortcut is not None else x) + h


class Attention(nn.Module):
    def __init__(self, c, groups, eps=1e-6):
        super().__init__()
        self.group_norm = nn.GroupNorm(groups, c, eps=eps)
        self.to_q = nn.Linear(c, c); self.to_k = nn.Linear(c, c); self.to_v = nn.Linear(c, c); self.to_out = nn.ModuleList([nn.Linear(c, c)])

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.group_norm(x).view(B, C, H * W).transpose(1, 2)
        q, k, v = self.to_q(h)[:, None], self.to_k(h)[:, None], self.to_v(h)[:, None]
        o = F.scaled_dot_product_attention(q, k, v)[:, 0]
        return x + self.to_out[0](o).transpose(1, 2).view(B, C, H, W)


class Downsample2D(nn.Module):
    def __init__(self, c):
        super().__init__(); self.conv = nn.Conv2d(c, c, 3, stride=2, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample2D(nn.Module):
    def __init__(self, c):
        super().__init__(); self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class _Block(nn.Module):
    def __init__(self, cin, cout, n, groups, down=False, up=False):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(cin if i == 0 else cout, cout, groups) for i in range(n)])
        if down: self.downsamplers = nn.ModuleList([Downsample2D(cout)])
        if up: self.upsamplers = nn.ModuleList([Upsample2D(cout)])

    def forward(self, x):
        for r in self.resnets: x = r(x)
        for m in getattr(self, "downsamplers", []): x = m(x)
        for m in getattr(self, "upsamplers", []): x = m(x)
        return x


class MidBlock(nn.Module):
    def __init__(self, c, groups):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(c, c, groups), ResnetBlock2D(c, c, groups)]); self.attentions = nn.ModuleList([Attention(c, groups)])

    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Encoder(nn.Module):
    def __init__(self, block_out_channels, layers_per_block, latent_channels, norm_num_groups, in_channels, **_):
        super().__init__()
        ch = block_out_channels; g = norm_num_groups
        self.conv_in = nn.Conv2d(in_channels, ch[0], 3, padding=1)
        self.down_blocks = nn.ModuleList([_Block(ch[max(i - 1, 0)] if i else ch[0], ch[i], layers_per_block, g, down=i < len(ch) - 1) for i in range(len(ch))])
        self.mid_block = MidBlock(ch[-1], g)
        self.conv_norm_out = nn.GroupNorm(g, ch[-1], eps=1e-6); self.conv_out = nn.Conv2d(ch[-1], 2 * latent_channels, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for b in self.down_blocks: x = b(x)
        return self.conv_out(F.silu(self.conv_norm_out(self.mid_block(x))))


class Decoder(nn.Module):
    def __init__(self, block_out_channels, layers_per_block, latent_channels, norm_num_groups, out_channels, **_):
        super().__init__()
        rch = list(reversed(block_out_channels)); g = norm_num_groups
        self.conv_in = nn.Conv2d(latent_channels, rch[0], 3, padding=1)
        self.mid_block = MidBlock(rch[0], g)
        blocks, prev = [], rch[0]
        for i, c in enumerate(rch):
            blocks.append(_Block(prev, c, layers_per_block + 1, g, up=i < len(rch) - 1)); prev = c
        self.up_blocks = nn.ModuleList(blocks)
        self.conv_norm_out = nn.GroupNorm(g, rch[-1], eps=1e-6); self.conv_out = nn.Conv2d(rch[-1], out_channels, 3, padding=1)

    def forward(self, z):
        x = self.mid_block(self.conv_in(z))
        for b in self.up_blocks: x = b(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class AutoencoderKL(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        cfg = {**SD_VAE_CONFIG, **cfg}; L = cfg["latent_channels"]
        self.encoder = Encoder(**cfg); self.decoder = Decoder(**cfg)
        self.quant_conv = nn.Conv2d(2 * L, 2 * L, 1); self.post_quant_conv = nn.Conv2d(L, L, 1); self.L = L

    @torch.no_grad()
    def encode_mean(self, x):
        """x in [-1, 1] (N, 3, H, W) -> posterior mean (N, 4, H/8, W/8), unscaled."""
        return self.quant_conv(self.encoder(x))[:, : self.L]

    @torch.no_grad()
    def decode(self, z):
        return self.decoder(self.post_quant_conv(z))


_OLD = {"query.": "to_q.", "key.": "to_k.", "value.": "to_v.", "proj_attn.": "to_out.0."}


def convert_state_dict(sd):
    """Rename old-format attention keys; squeeze 1x1-conv attention weights to linear."""
    out = {}
    for k, v in sd.items():
        nk = k
        if ".attentions." in k:
            for a, b in _OLD.items():
                if "." + a in k: nk = k.replace("." + a, "." + b)
            if v.ndim == 4 and v.shape[-1] == 1: v = v[:, :, 0, 0]
        out[nk] = v
    return out


def load_sd_vae(path, device="cpu"):
    """path: a folder holding config.json and diffusion_pytorch_model.safetensors (stabilityai/sd-vae-ft-ema)."""
    from safetensors.torch import load_file
    cfg = {}
    cj = os.path.join(path, "config.json")
    if os.path.exists(cj):
        c = json.load(open(cj)); cfg = {k: (tuple(c[k]) if isinstance(c.get(k), list) else c[k]) for k in SD_VAE_CONFIG if k in c}
    m = AutoencoderKL(**cfg)
    sd = convert_state_dict(load_file(os.path.join(path, "diffusion_pytorch_model.safetensors")))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"SD-VAE weights do not match: missing {missing[:5]}..., unexpected {unexpected[:5]}...")
    return m.to(device).eval()
