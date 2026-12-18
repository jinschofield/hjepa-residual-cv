"""CDiT denoiser for the high-level model (ID-WM Sec 6.10: "we employ a CDiT [10] backbone"; [10] = NWM, Bar et al. CVPR 2025).

Follows NWM's code (github.com/facebookresearch/nwm, models.py, read 2026-12-11) block for block:
  CDiTBlock: adaLN-Zero with 11 modulation vectors from c:
     x += gate_msa * SelfAttn(modulate(norm1(x), shift_msa, scale_msa))                      (timm Attention, qkv_bias=True)
     x_cond = modulate(norm_cond(x_cond), shift_ca_xcond, scale_ca_xcond)                       (the CONTEXT tokens are modulated too)
     x += gate_ca_x * CrossAttn(q = modulate(norm2(x), shift_ca_x, scale_ca_x), k = v = x_cond) (nn.MultiheadAttention, add_bias_kv=True)
     x += gate_mlp * Mlp(modulate(norm3(x), shift_mlp, scale_mlp))                              (GELU tanh, ratio 4)
  all norms LayerNorm(elementwise_affine=False, eps 1e-6); FinalLayer = adaLN (shift, scale) + linear; patch embedding shared by the
  target and the context frames; learned positional embedding pos_embed (context_size + 1, num_patches, hidden), init N(0, 0.02);
  timestep embedder (sinusoidal 256 -> MLP); NWM's relative-time embedder (a second TimestepEmbedder) embeds ID-WM's Delta (Sec 3.1: "c is
  the temporal distance Delta"); c = t_emb + Delta_emb (NWM adds an action embedding; ID-WM has no action). Init as NWM (xavier for
  Linear, zero adaLN and zero output layer). Because the context is modulated by c (which contains the diffusion step), its keys/values
  change at every DDIM step and are not cached; only the context's patch embedding is computed once per chain step (`embed_context`).
Deviation (stated): learn_sigma = False. NWM trains a learned-range variance with the hybrid loss; ID-WM Eq. 2 is the epsilon loss
only, and deterministic DDIM (Eq. 3) never uses the variance.
Sizes as NWM/DiT: S (12, 384, 6), B (12, 768, 12), L (24, 1024, 16), XL (28, 1152, 16); "tiny" is for unit tests only. Context size 1
(the current state s_t).

Two tokenizers: image latents (C, H, W) with patch size p (SD-VAE 4x8x8, p=1 -> 64 tokens; NWM uses p=2 on 32x32 latents, also 256
tokens -> we keep one token per latent pixel), and flat vectors (D,) split into n_tok tokens (the H-JEPA level-1 latent ablation)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"tiny": (2, 32, 2), "S": (12, 384, 6), "B": (12, 768, 12), "L": (24, 1024, 16), "XL": (28, 1152, 16)}


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden, freq=256):
        super().__init__(); self.freq = freq
        self.mlp = nn.Sequential(nn.Linear(freq, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t):
        half = self.freq // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        a = t.float()[:, None] * f[None]
        return self.mlp(torch.cat([torch.cos(a), torch.sin(a)], -1))


class ImageTokens(nn.Module):
    def __init__(self, shape, patch, hidden):
        super().__init__()
        C, H, W = shape; self.C, self.H, self.W, self.p = C, H, W, patch
        self.gh, self.gw = H // patch, W // patch; self.n = self.gh * self.gw; self.out_dim = C * patch * patch
        self.proj = nn.Linear(self.out_dim, hidden)          # = NWM's PatchEmbed (Conv2d k=p, stride=p) on a flattened patch

    def tokens(self, x):                                        # (B, C, H, W) -> (B, n, C p p)
        B, p = x.shape[0], self.p
        x = x.reshape(B, self.C, self.gh, p, self.gw, p).permute(0, 2, 4, 3, 5, 1)
        return x.reshape(B, self.n, p * p * self.C)

    def untokens(self, t):                                      # inverse of tokens
        B, p = t.shape[0], self.p
        x = t.reshape(B, self.gh, self.gw, p, p, self.C).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, self.C, self.H, self.W)

    def embed(self, x):
        return self.proj(self.tokens(x))


class VectorTokens(nn.Module):
    def __init__(self, D, n_tok, hidden):
        super().__init__()
        assert D % n_tok == 0, f"latent dim {D} not divisible by n_tok {n_tok}"
        self.D, self.n = D, n_tok; self.out_dim = D // n_tok
        self.proj = nn.Linear(self.out_dim, hidden)

    def tokens(self, x):
        return x.reshape(x.shape[0], self.n, self.out_dim)

    def untokens(self, t):
        return t.reshape(t.shape[0], self.D)

    def embed(self, x):
        return self.proj(self.tokens(x))


class SelfAttention(nn.Module):                                   # timm Attention(qkv_bias=True), no q/k norm
    def __init__(self, hidden, heads):
        super().__init__(); self.h = heads
        self.qkv = nn.Linear(hidden, 3 * hidden); self.proj = nn.Linear(hidden, hidden)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))


class CDiTBlock(nn.Module):
    def __init__(self, hidden, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6); self.attn = SelfAttention(hidden, heads)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.norm_cond = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.cttn = nn.MultiheadAttention(hidden, num_heads=heads, add_bias_kv=True, bias=True, batch_first=True)
        self.norm3 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        m = int(hidden * mlp_ratio); self.mlp = nn.Sequential(nn.Linear(hidden, m), nn.GELU(approximate="tanh"), nn.Linear(m, hidden))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 11 * hidden))

    def forward(self, x, c, x_cond):
        (s_msa, sc_msa, g_msa, s_cx, sc_cx, s_ca, sc_ca, g_ca, s_mlp, sc_mlp, g_mlp) = self.adaLN_modulation(c).chunk(11, -1)
        x = x + g_msa[:, None] * self.attn(modulate(self.norm1(x), s_msa, sc_msa))
        xc = modulate(self.norm_cond(x_cond), s_cx, sc_cx)
        x = x + g_ca[:, None] * self.cttn(query=modulate(self.norm2(x), s_ca, sc_ca), key=xc, value=xc, need_weights=False)[0]
        return x + g_mlp[:, None] * self.mlp(modulate(self.norm3(x), s_mlp, sc_mlp))


class CDiT(nn.Module):
    def __init__(self, size="S", latent_shape=(4, 8, 8), patch=1, n_tok=8, max_delta=32, mlp_ratio=4.0, context_size=1):
        super().__init__()
        depth, hidden, heads = SIZES[size]
        self.cfg = dict(size=size, latent_shape=tuple(latent_shape), patch=patch, n_tok=n_tok, max_delta=max_delta, mlp_ratio=mlp_ratio, context_size=context_size)
        self.tok = ImageTokens(latent_shape, patch, hidden) if len(latent_shape) == 3 else VectorTokens(latent_shape[0], n_tok, hidden)
        self.context_size = context_size
        self.pos_embed = nn.Parameter(torch.zeros(context_size + 1, self.tok.n, hidden))   # NWM: context frames, then the target frame
        self.t_embedder = TimestepEmbedder(hidden); self.time_embedder = TimestepEmbedder(hidden)   # time_embedder: NWM rel_t -> Delta
        self.blocks = nn.ModuleList([CDiTBlock(hidden, heads, mlp_ratio) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden)); self.final = nn.Linear(hidden, self.tok.out_dim)
        self._init()

    def _init(self):                                              # NWM initialize_weights
        def f(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
        self.apply(f)
        nn.init.normal_(self.pos_embed, std=0.02)
        for e in (self.t_embedder, self.time_embedder):
            nn.init.normal_(e.mlp[0].weight, std=0.02); nn.init.normal_(e.mlp[2].weight, std=0.02)
        for b in self.blocks:
            nn.init.zeros_(b.adaLN_modulation[-1].weight); nn.init.zeros_(b.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_ada[-1].weight); nn.init.zeros_(self.final_ada[-1].bias); nn.init.zeros_(self.final.weight); nn.init.zeros_(self.final.bias)

    def embed_context(self, ctx):
        """ctx: (B, *latent_shape) current latents (context_size = 1) -> (B, n, hidden) embedded context tokens (patch embedding +
        context positional embedding). Independent of the diffusion step, so computed once per chain step and reused across DDIM steps."""
        return self.tok.embed(ctx) + self.pos_embed[: self.context_size].reshape(1, -1, self.pos_embed.shape[-1])

    def forward(self, x, t, ctx_tok, delta):
        """x: (B, *latent_shape) noisy subgoal latent; t: (B,) diffusion step; ctx_tok: from embed_context; delta: (B,) subgoal radius."""
        c = self.t_embedder(t) + self.time_embedder(delta)
        h = self.tok.embed(x) + self.pos_embed[self.context_size :]
        for b in self.blocks:
            h = b(h, c, ctx_tok)
        sh, sc = self.final_ada(c).chunk(2, -1)
        return self.tok.untokens(self.final(modulate(self.final_norm(h), sh, sc)))
