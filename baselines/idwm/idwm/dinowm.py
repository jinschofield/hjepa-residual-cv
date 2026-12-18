"""Low-level world model: DINO-WM's ViT predictor on SD-VAE latent patches (ID-WM Sec 3.1.2 and 4.6: "ID-WM uses DINO-WM as its
low-level world model"; Tables 11-12).

DINO-WM (Zhou et al. 2024, github.com/gaoyuezhou/dino_wm) code conventions kept here:
  - tokens (concat_dim=1): every patch token of a frame = [visual patch feature, proprio embedding, action embedding]
    (models/visual_world_model.py::encode, num_proprio_repeat = num_action_repeat = 1);
  - action encoder = Conv1d(k=1) over the frameskip-concatenated action (5 x 2 = 10 dims for Push-T) to 10 dims (action_emb_dim=10);
    proprio encoder = Conv1d(k=1) over the 4-d Push-T proprio (agent xy + agent velocity, normalised) to 10 dims (proprio_emb_dim=10);
  - predictor = vit-pytorch style Transformer (pre-norm, dim_head 64, no qkv bias), learned positional embedding over (frame, patch),
    frame-causal attention mask, teacher-forced next-frame prediction from num_hist=3 frames;
  - loss = MSE over the non-action dims (visual + proprio), the proprio target being the detached embedding of the next proprio
    (visual_world_model.py::forward, z_loss);
  - rollout: predict, keep the predicted frame (visual and proprio parts), replace only its action part with the next action's
    embedding (replace_actions_from_z), window of at most num_hist frames; the planning cost reads the proprio of patch 0
    (separate_emb).
Two configurations (DESIGN.md 2.3):
  - "wide"  = DINO-WM's own predictor config (conf/predictor/vit.yaml: depth 6, heads 16, mlp_dim 2048, dropout 0.1, emb_dropout 0) at
    DINO-WM's width: the 4-channel SD-VAE patch is linearly embedded to 384 dims (the width of DINO-WM's DINOv2 ViT-S/14 patch feature),
    so the token is 384 + 10 + 10 = 404 dims as in DINO-WM. The predicted visual feature is read out to the 4-channel latent by a linear
    head; the loss and the planning cost are on that latent (the frozen-encoder target of DINO-WM), and the next step's input is the
    embedding of the predicted latent (`vis_dim=384`).
  - "narrow" = ID-WM Table 12 literally (depth 6, heads 8, MLP 64, dropout 0) on the raw 4-channel patch: token 4 + 10 + 10 = 24 dims
    (`vis_dim=0`).
The loss weights visual and proprio per element as DINO-WM's MSE does over its 384 visual + 10 proprio dims (VIS_ELEMS_DINO)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

VIS_ELEMS_DINO = 384    # DINOv2 ViT-S/14 patch width = number of visual elements per patch in DINO-WM's z_loss


def frame_causal_mask(n_frames, n_patches, device=None):
    f = torch.arange(n_frames, device=device).repeat_interleave(n_patches)
    return f[None, :] <= f[:, None]                                  # (N, N) True = may attend


class FeedForward(nn.Module):
    def __init__(self, dim, hidden, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner = heads * dim_head; self.heads = heads; self.p = dropout
        self.norm = nn.LayerNorm(dim); self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x, mask):
        B, N, _ = x.shape
        q, k, v = (t.view(B, N, self.heads, -1).transpose(1, 2) for t in self.to_qkv(self.norm(x)).chunk(3, -1))
        # DINO-WM applies dropout to the attention weights (attn = self.dropout(attn))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:N, :N], dropout_p=self.p if self.training else 0.0)
        return self.to_out(o.transpose(1, 2).reshape(B, N, -1))


class ViTPredictor(nn.Module):
    def __init__(self, n_patches, n_frames, dim, depth=6, heads=8, mlp_dim=64, dim_head=64, dropout=0.0, emb_dropout=0.0):
        super().__init__()
        self.P, self.T = n_patches, n_frames
        self.pos_embedding = nn.Parameter(torch.randn(1, n_frames * n_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, heads, dim_head, dropout), FeedForward(dim, mlp_dim, dropout)]) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("mask", frame_causal_mask(n_frames, n_patches), persistent=False)

    def forward(self, x):                                            # x: (B, t*P, dim), t <= n_frames
        x = self.dropout(x + self.pos_embedding[:, : x.shape[1]])
        for attn, ff in self.layers:
            x = attn(x, self.mask) + x
            x = ff(x) + x
        return self.norm(x)


class LowLevelWM(nn.Module):
    """f_lo(s_{t+1} | s_{t-k:t}, a_{t-k:t}) on SD-VAE latents (C, H, W), with DINO-WM's proprio stream."""

    def __init__(self, latent_shape=(4, 8, 8), action_dim=10, action_emb_dim=10, proprio_dim=4, proprio_emb_dim=10, num_hist=3, depth=6,
                 heads=8, mlp_dim=64, dim_head=64, dropout=0.0, emb_dropout=0.0, vis_dim=0):
        super().__init__()
        C, H, W = latent_shape
        self.cfg = dict(latent_shape=tuple(latent_shape), action_dim=action_dim, action_emb_dim=action_emb_dim, proprio_dim=proprio_dim,
                        proprio_emb_dim=proprio_emb_dim, num_hist=num_hist, depth=depth, heads=heads, mlp_dim=mlp_dim, dim_head=dim_head,
                        dropout=dropout, emb_dropout=emb_dropout, vis_dim=vis_dim)
        self.C, self.P, self.num_hist, self.E = C, H * W, num_hist, action_emb_dim
        self.Ep = proprio_emb_dim if proprio_dim else 0
        self.Dv = vis_dim if vis_dim else C
        self.action_encoder = nn.Conv1d(action_dim, action_emb_dim, kernel_size=1)
        self.proprio_encoder = nn.Conv1d(proprio_dim, proprio_emb_dim, kernel_size=1) if proprio_dim else None
        if vis_dim:
            self.vis_in, self.vis_out = nn.Linear(C, vis_dim), nn.Linear(vis_dim, C)
        else:
            self.vis_in = self.vis_out = None
        self.width = self.Dv + self.Ep + action_emb_dim
        self.predictor = ViTPredictor(self.P, num_hist, self.width, depth, heads, mlp_dim, dim_head, dropout, emb_dropout)

    # ------------------------------------------------------------------ layout helpers
    def patches(self, z):                                            # (B, T, C, H, W) -> (B, T, P, C)
        B, T = z.shape[:2]
        return z.reshape(B, T, self.C, self.P).transpose(2, 3)

    def unpatch(self, p, hw):                                        # (B, T, P, C) -> (B, T, C, H, W)
        B, T = p.shape[:2]
        return p.transpose(2, 3).reshape(B, T, self.C, *hw)

    def embed_actions(self, a):                                      # (B, T, action_dim) -> (B, T, E)
        return self.action_encoder(a.transpose(1, 2)).transpose(1, 2)

    def embed_proprio(self, p):                                      # (B, T, proprio_dim) -> (B, T, Ep)
        return self.proprio_encoder(p.transpose(1, 2)).transpose(1, 2)

    def vis_feat(self, vis):                                         # (B, T, P, C) latent -> (B, T, P, Dv)
        return self.vis_in(vis) if self.vis_in is not None else vis

    def vis_latent(self, feat):                                      # (B, T, P, Dv) -> (B, T, P, C)
        return self.vis_out(feat) if self.vis_out is not None else feat

    def obs_tokens(self, vis, prop):
        """vis (B, T, P, C) latents, prop (B, T, proprio_dim) normalised or None -> (B, T, P, Dv + Ep) observation part of the token."""
        f = self.vis_feat(vis)
        if self.Ep:
            f = torch.cat([f, self.embed_proprio(prop)[:, :, None].expand(-1, -1, self.P, -1)], -1)
        return f

    def tokens(self, obs_tok, a_emb):                                # (B, T, P, Dv+Ep), (B, T, E) -> (B, T, P, width)
        return torch.cat([obs_tok, a_emb[:, :, None].expand(-1, -1, self.P, -1)], -1)

    def predict(self, tok):                                          # (B, t, P, width) -> (B, t, P, width) next-frame tokens
        B, t = tok.shape[:2]
        return self.predictor(tok.reshape(B, t * self.P, -1)).reshape(B, t, self.P, -1)

    # ------------------------------------------------------------------ training
    def loss(self, z, a, prop=None, parts=False):
        """DINO-WM training step: z (B, h+1, C, H, W) latents at frameskip spacing, a (B, h+1, action_dim), prop (B, h+1, proprio_dim).
        Frames 0..h-1 (with their actions) predict frames 1..h. Visual: MSE on the latent; proprio: MSE on the embedding of the next
        proprio (detached target, as DINO-WM's z_tgt.detach()); combined with DINO-WM's per-element weights (384 visual : 10 proprio)."""
        h = self.num_hist; vis = self.patches(z)
        obs = self.obs_tokens(vis[:, :h], prop[:, :h] if self.Ep else None)
        out = self.predict(self.tokens(obs, self.embed_actions(a[:, :h])))
        lv = F.mse_loss(self.vis_latent(out[..., : self.Dv]), vis[:, 1 : h + 1])
        if not self.Ep:
            return (lv, {"visual": lv.detach(), "proprio": torch.zeros(())}) if parts else lv
        tgt = self.embed_proprio(prop[:, 1 : h + 1])[:, :, None].expand(-1, -1, self.P, -1).detach()
        lp = F.mse_loss(out[..., self.Dv : self.Dv + self.Ep], tgt)
        loss = (VIS_ELEMS_DINO * lv + self.Ep * lp) / (VIS_ELEMS_DINO + self.Ep)
        return (loss, {"visual": lv.detach(), "proprio": lp.detach()}) if parts else loss

    # ------------------------------------------------------------------ planning
    def rollout(self, hist_vis, hist_act, plan, hist_prop=None, return_proprio=False):
        """hist_vis (B, h, P, C) observed frames (h <= num_hist, last = now); hist_act (B, h-1, action_dim) actions executed between them;
        plan (B, L, action_dim) planned actions from now; hist_prop (B, h, proprio_dim) observed proprio (normalised; needed if Ep).
        Returns the predicted (B, L, P, C) latents after each planned action (and the patch-0 proprio embeddings (B, L, Ep) or None)."""
        acts = torch.cat([hist_act, plan], 1) if hist_act is not None and hist_act.shape[1] else plan
        a_emb = self.embed_actions(acts)
        obs = self.obs_tokens(hist_vis, hist_prop if self.Ep else None)  # (B, h, P, Dv+Ep)
        lats, pes = [], []
        for k in range(plan.shape[1]):
            n = obs.shape[1]; lo = max(0, n - self.num_hist)
            out = self.predict(self.tokens(obs[:, lo:], a_emb[:, lo:n]))[:, -1:]
            lat = self.vis_latent(out[..., : self.Dv])
            lats.append(lat[:, 0])
            nxt = self.vis_feat(lat)                                  # next input = embedding of the predicted latent
            if self.Ep:
                pp = out[..., self.Dv : self.Dv + self.Ep]                # predicted proprio part kept as is (DINO-WM rollout)
                pes.append(pp[:, 0, 0]); nxt = torch.cat([nxt, pp], -1)
            obs = torch.cat([obs, nxt], 1)
        lats = torch.stack(lats, 1)
        if return_proprio:
            return lats, (torch.stack(pes, 1) if self.Ep else None)
        return lats
