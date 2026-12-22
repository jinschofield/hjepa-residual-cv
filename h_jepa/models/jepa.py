"""JEPA Model Implementation"""
import os

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


def _run_encoder(encoder, x):
    if x.ndim >= 4:
        return encoder(x, interpolate_pos_encoding=True)
    return encoder(x)


def _split_encoder_output(
    encoder_output,
    allow_cls_token: bool = True,
) -> torch.Tensor:
    hidden = (
        encoder_output.last_hidden_state
        if hasattr(encoder_output, "last_hidden_state")
        else encoder_output
    )

    if hidden.ndim == 2:
        return hidden
    if hidden.ndim == 3 and allow_cls_token:
        return hidden[:, 0]

    if hidden.ndim == 3:
        raise ValueError(
            "Chunked temporal encoder inputs must be collapsed by the encoder "
            "to rank-2 shape (B*T, D); got rank-3 output "
            f"with shape {tuple(hidden.shape)}"
        )

    raise ValueError(
        "Encoder output must be rank-2 or rank-3, "
        f"got shape {tuple(hidden.shape)}"
    )


class ProjectedEncoder(nn.Module):
    """Encoder followed by its projection head."""

    def __init__(self, encoder, projector=None):
        super().__init__()
        self.encoder = encoder
        self.projector = projector or nn.Identity()

    def forward(self, x, *, allow_cls_token: bool = True):
        output = _run_encoder(self.encoder, x)
        hidden = _split_encoder_output(output, allow_cls_token=allow_cls_token)
        return self.projector(hidden)

    def encode_info(self, info, *, key: str, allow_cls_token: bool = True):
        x = rearrange(info[key].float(), "b t ... -> (b t) ...")
        return {"embed": self(x, allow_cls_token=allow_cls_token)}


class FusionEncoder(nn.Module):
    """Encode pixel/proprio streams and fuse them into the model embedding."""

    def __init__(
        self,
        pixel_encoder,
        proprio_encoder,
        projector=None,
        proprio_key: str = "proprio",
    ):
        super().__init__()
        self.pixel_encoder = pixel_encoder
        self.proprio_encoder = proprio_encoder
        self.projector = projector or nn.Identity()
        self.proprio_key = proprio_key

    def encode_info(self, info, *, key: str, allow_cls_token: bool = True):
        if self.proprio_key not in info:
            raise KeyError(
                "FusionEncoder requires a proprio stream, but "
                f"'{self.proprio_key}' is missing from input"
            )

        pixel_embed = self.pixel_encoder.encode_info(
            info,
            key=key,
            allow_cls_token=allow_cls_token,
        )["embed"]
        proprio_embed = self.proprio_encoder.encode_info(
            info,
            key=self.proprio_key,
            allow_cls_token=allow_cls_token,
        )["embed"]
        embed = self.projector(torch.cat([pixel_embed, proprio_embed], dim=-1))
        return {
            "embed": embed,
            "pixel_embed": pixel_embed,
            "proprio_embed": proprio_embed,
        }


class ProjectedPredictor(nn.Module):
    """Predictor followed by its projection head."""

    def __init__(self, predictor, projector=None):
        super().__init__()
        self.predictor = predictor
        self.projector = projector or nn.Identity()

    def forward(self, emb, act_emb):
        preds = self.predictor(emb, act_emb)
        preds = self.projector(rearrange(preds, "b t d -> (b t) d"))
        return rearrange(preds, "(b t) ... -> b t ...", b=emb.size(0))


def segment_states_and_actions(jepa, emb1, act1, seg_len, d_max):
    """Variable-length chunking of a level-1 stream for a segmented upper level.
    emb1 (B, T, D) level-1 states, act1 (B, T, Da) level-1 action embeddings, seg_len (B, n) segment lengths in level-1 steps.
    Returns h (B, n+1, D2): the upper encoder at the n+1 boundary states; c (B, n, D2): the conditioning of each segment
    (pooled macro-action embedding + duration embedding); latent (B, n, macro_dim): the pooled macro-actions."""
    B, n = seg_len.shape
    cum = torch.cat([seg_len.new_zeros(B, 1), seg_len.cumsum(1)], 1)                                    # (B, n+1) boundary indices
    states = torch.gather(emb1, 1, cum[:, :, None].expand(B, n + 1, emb1.shape[-1]))
    h = jepa.encoder.encode_info({"x": states}, key="x")["embed"].view(B, n + 1, -1)
    offs = torch.arange(d_max, device=emb1.device)
    idx = (cum[:, :n, None] + offs[None, None]).clamp(max=emb1.shape[1] - 1)                              # (B, n, d_max)
    valid = offs[None, None] < seg_len[:, :, None]
    chunks = torch.gather(act1, 1, idx.reshape(B, -1)[:, :, None].expand(B, n * d_max, act1.shape[-1])).view(B, n, d_max, -1)
    chunks = chunks * valid[..., None].to(chunks.dtype)
    latent = jepa.action_encoder(chunks, ~valid)                                                             # (B, n, macro_dim)
    if getattr(jepa, "skill_vae", None) is not None: latent = jepa.skill_vae(latent, h[:, :n], chunks, valid)   # Dec 22 Skill-JEPA baseline (skillvae.py): sampled skill in training, posterior mean otherwise; absent by default
    c = jepa.action_embed(latent) + jepa.dur_embed((seg_len.to(latent.dtype) / d_max)[..., None])
    return h, c, latent


def compose_lower(jepa_lower, states, acts, start, n, d_max, history=3):
    """Roll the (frozen) lower level forward through a segment, teacher-forced on the recorded lower-level action embeddings.
    states (B, T, D): the lower level's true states along the span (true before the segment start, overwritten by predictions after);
    acts (B, T, Da): its action embeddings; start (B,): index of the segment's first state; n (B,): segment length in lower steps.
    Returns the composed state at the segment end, (B, D).  Context for each lower step: the last `history` available states."""
    B, T, D = states.shape; work = states.clone(); rows = torch.arange(B, device=states.device)
    with torch.no_grad():
        for j in range(int(d_max)):
            active = j < n
            if not bool(active.any()): break
            t = (start + j).clamp(max=T - 2)
            for L in range(1, history + 1):
                sel = active & ((t + 1).clamp(max=history) == L)
                if not bool(sel.any()): continue
                r = rows[sel]; idx = t[sel][:, None] + torch.arange(-L + 1, 1, device=states.device)
                s_ctx = torch.gather(work[r], 1, idx[..., None].expand(-1, -1, D)); a_ctx = torch.gather(acts[r], 1, idx[..., None].expand(-1, -1, acts.shape[-1]))
                work[r, t[r] + 1] = jepa_lower.predict(s_ctx, a_ctx)[:, -1].to(work.dtype)
    return work[rows, (start + n).clamp(max=T - 1)]


class JEPA(nn.Module):
    def __init__(
        self,
        encoder,
        predictor,
        action_embed,
        action_encoder=None,
        level:int=1,
        action_queue_size: int = 0,
        temporal_stride: int = 1,
        temporal_window_size: int = 1,
        target_length: int | None = None,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_embed = action_embed
        self.action_encoder = action_encoder or nn.Identity()
        self.level = level
        self.temporal_stride = int(temporal_stride)
        self.temporal_window_size = int(temporal_window_size)
        self.target_length = None if target_length is None else int(target_length)
        self.configure_action_queue(action_queue_size)

    def configure_segmentation(self, d_min: int, d_max: int, embed_dim: int, dur_hidden: int = 64, head_hidden: int = 256, env_action_dim: int | None = None, cond_dim: int | None = None):
        """Variable-length segments: a duration embedding added to the macro-action conditioning and a duration head
        predicting the segment length (classes d_min .. d_max) from the boundary state and the macro-action conditioning.
        `env_action_dim` marks a segmented level 1: its blocks are d_min .. d_max env steps, pooled by `action_encoder`
        (a SequenceEncoder over the env actions) instead of the flattened fixed-frameskip block."""
        from .module import MLP
        self.seg_d_min, self.seg_d_max = int(d_min), int(d_max)
        if env_action_dim is not None: self.seg_action_dim = int(env_action_dim)
        cond_dim = int(cond_dim) if cond_dim else int(embed_dim)      # width of the macro-action conditioning (= the state width unless action_embed is the identity, as in the DROID configs)
        self.dur_embed = MLP(1, dur_hidden, cond_dim)
        self.dur_head = MLP(embed_dim + cond_dim, head_hidden, self.seg_d_max - self.seg_d_min + 1)

    def configure_ppe(self, embed_dim: int, cond_dim: int, hidden: int = 256, detach: bool = True, lam: float = 0.0):
        """Predicted-performance-error head (Nov 15, after Meirhaeghe 2026): from a boundary state and the conditioning of the segment that
        leaves it, predict log of the squared error this level's predictor will make at the segment's end. `detach`: the head's loss does not
        reach the encoder/predictor (post-hoc or auxiliary-only); `lam`: planning-time weight of the predicted error along the plan (0 = off)."""
        from .module import MLP
        self.ppe_head = MLP(int(embed_dim) + int(cond_dim), hidden, 1); self.ppe_detach = bool(detach); self.ppe_lambda = float(lam)

    def ppe(self, h, c):
        """(B, T, D), (B, T, Dc) -> predicted log squared error (B, T) of the prediction that leaves each state with each conditioning."""
        x = torch.cat([h, c], -1)
        if getattr(self, "ppe_detach", True): x = x.detach()
        return self.ppe_head(x.reshape(-1, x.shape[-1])).view(*h.shape[:2])

    def predict_duration(self, h, c):
        """(B, T, D), (B, T, D) -> predicted segment lengths (B, T) in level-1 steps."""
        logits = self.dur_head(torch.cat([h, c], -1).reshape(-1, h.shape[-1] + c.shape[-1])).view(*h.shape[:2], -1)
        return logits.argmax(-1) + self.seg_d_min

    def configure_explicit_lower_actions(self, lower, mode: str = "none", embed_dim: int | None = None):
        """Residual designs (Oct 26, Q12): this level's planning action is an explicit sequence of d_max lower-level macro-action
        latents (held length fills the first l slots).  The level composes the frozen lower level through them with compose_lower;
        mode "target": predict the residual on top of E(composed); mode "cond": the composed state enters the conditioning;
        mode "none": composition unused (the control: same action space, the pooled macro-action only)."""
        self._lower_ref = (lower,)                                                  # tuple: shared reference, not a registered submodule
        self.explicit_mode = mode
        if mode == "cond" and not hasattr(self, "comp_embed"):
            D = int(embed_dim); self.comp_embed = nn.Linear(D, D); nn.init.zeros_(self.comp_embed.weight); nn.init.zeros_(self.comp_embed.bias)

    @property
    def lower(self):
        return self._lower_ref[0]

    def composed_base(self, lower_states, lower_acts, start, n):
        """E(composed lower state) for a segment: lower_states (B, T, D2), lower_acts (B, T, Da2), start/n (B,)."""
        z = compose_lower(self.lower, lower_states, lower_acts, start, n, self.seg_d_max)
        return self.encoder.encode_info({"x": z[:, None]}, key="x")["embed"].view(z.shape[0], -1)

    def rollout_explicit(self, info, action_sequence, history_size: int = 1):
        """Planning rollout for the explicit-lower-action mode. action_sequence (B, S, T, d_max * dim2): per planned segment, d_max
        lower-level macro-action latents; the segment length l (force_dur, else the duration head) marks the valid slots.  Each
        segment: the frozen lower level is composed open-loop from its running state through the l latents; u = pooled macro-action,
        c = W_a u + dur(l); prediction = E(composed) + P(residual) ["target"], P with c + comp_embed(E(composed)) ["cond"], or P alone
        ["none", the control].  Per-sample lengths are supported through the max length per step; held lengths are exact."""
        lower = self.lower; d_max = int(self.seg_d_max); dim2 = int(lower.action_encoder.output_dim)
        emb = info["embed_0"]; B, S, T = action_sequence.shape[:3]
        if os.environ.get("HJEPA_DBG_SHAPES"): print(f"DBG rollout_explicit level={self.level} actions={tuple(action_sequence.shape)} embed_0={tuple(info['embed_0'].shape)} lower={tuple(info['lower_embed_0'].shape)} mode={self.explicit_mode}", flush=True)
        if emb.ndim == 3: emb = emb.unsqueeze(1).expand(B, S, -1, -1)
        z2 = info["lower_embed_0"]
        if z2.ndim == 3: z2 = z2.unsqueeze(1).expand(B, S, -1, -1)
        emb = rearrange(emb, "b s t d -> (b s) t d").clone().float(); z0 = rearrange(z2[:, :, -1], "b s d -> (b s) d").float()
        acts = rearrange(action_sequence, "b s t (k a) -> (b s) t k a", k=d_max, a=dim2).float()
        BS = emb.shape[0]; dev = emb.device
        seq_states = z0[:, None]; seq_acts = z0.new_zeros(BS, 0, lower.action_embed(acts[:, 0, :1]).shape[-1])
        fd = self._forced_dur(torch.zeros(BS, dtype=torch.long, device=dev))
        conds, durs = [], []
        for t in range(T):
            a2 = lower.action_embed(acts[:, t])                                                             # (BS, d_max, Da2)
            if fd is not None: l = fd.clone()
            else:
                pooled0 = self.action_encoder(a2[:, None], torch.zeros(BS, 1, d_max, dtype=torch.bool, device=dev))[:, 0]
                l = self.predict_duration(emb[:, -1:], self.action_embed(pooled0)[:, None])[:, 0]
            if getattr(self, "min_dur", None): l = l.clamp(min=int(self.min_dur))
            valid = torch.arange(d_max, device=dev)[None] < l[:, None]
            u = self.action_encoder((a2 * valid[..., None].to(a2.dtype))[:, None], ~valid[:, None])[:, 0]    # (BS, macro)
            c = self.action_embed(u) + self.dur_embed((l.to(a2.dtype) / d_max)[..., None])
            Lcur = seq_states.shape[1]
            st_ext = torch.cat([seq_states, seq_states.new_zeros(BS, d_max, seq_states.shape[-1])], 1)
            ac_ext = torch.cat([seq_acts, a2], 1)
            ac_ext = torch.cat([ac_ext, ac_ext.new_zeros(BS, st_ext.shape[1] - ac_ext.shape[1], ac_ext.shape[-1])], 1) if ac_ext.shape[1] < st_ext.shape[1] else ac_ext[:, : st_ext.shape[1]]
            start = torch.full((BS,), Lcur - 1, device=dev, dtype=torch.long)
            zc = compose_lower(lower, st_ext, ac_ext, start, l, d_max)                                         # (BS, D2) composed lower state at the segment end
            base = self.encoder.encode_info({"x": zc[:, None]}, key="x")["embed"].view(BS, -1)
            if self.explicit_mode == "cond": c = c + self.comp_embed(base)
            conds.append(c); cseq = torch.stack(conds, 1)
            k = min(history_size, emb.shape[1], cseq.shape[1])
            pred = self.predict(emb[:, -k:], cseq[:, -k:])[:, -1]
            if self.explicit_mode == "target": pred = pred + base
            emb = torch.cat([emb, pred[:, None]], 1)
            lmax = int(l.max()); seq_states = torch.cat([seq_states, seq_states.new_zeros(BS, lmax - 1, seq_states.shape[-1]), zc[:, None]], 1) if lmax > 1 else torch.cat([seq_states, zc[:, None]], 1)
            seq_acts = torch.cat([seq_acts, a2[:, :lmax]], 1)
            durs.append(l)
        info["predicted_embed_0"] = rearrange(emb, "(b s) t d -> b s t d", b=B, s=S)
        info["predicted_dur_0"] = rearrange(torch.stack(durs, 1), "(b s) t -> b s t", b=B, s=S)
        return info

    def configure_factored(self, latent_dim: int, embed_dim: int, lam: float, hidden: int = 256):
        """Stationary design (Oct 26, Q14): next state = state + Delta(u, l) + eps(state, u, l).  Delta is the action's own effect, a
        function of the macro-action latent u and the length l only (delta_net); eps is the existing predictor's output, read as
        the context correction and penalised by lam * mean(eps^2) in training."""
        from .module import MLP
        self.factored_lambda = float(lam)
        self.delta_net = MLP(int(latent_dim) + 1, int(hidden), int(embed_dim))

    @property
    def factored(self) -> bool:
        return hasattr(self, "delta_net")

    def factored_combine(self, state, latent, dur, eps):
        """Nov 1 controls: full = state + Delta(u, l) + eps (default); resid = state + eps (no Delta: state-conditioned
        predictor with the identity skip); delta = state + Delta(u, l) (no eps: state-free predictor only); noskip = Delta(u, l) + eps (both paths, no identity skip)."""
        mode = getattr(self, "factored_mode", "full")
        if mode == "resid": return state + eps
        if mode == "delta": return state + self.action_effect(latent, dur)
        if mode == "noskip": return self.action_effect(latent, dur) + eps                                  # both paths, no identity skip
        return state + self.action_effect(latent, dur) + eps

    def _forced_dur(self, like):
        """The planning-time forced length for a (BS, ...) tensor `like`: force_dur int -> that value; 'random*' / 'adapt' -> self._call_dur,
        a scalar or a per-env (B,) tensor repeated over the BS // B samples.  None when the duration head decides."""
        fd = getattr(self, "force_dur", None)
        if isinstance(fd, str) and (fd.startswith("random") or fd in ("adapt", "adaptdown", "adaptup", "event", "pieces", "ppe")): fd = getattr(self, "_call_dur", None)
        if fd is None or fd is False: return None
        if torch.is_tensor(fd):
            fd = fd.to(like.device).long(); BS = like.shape[0]
            if fd.ndim == 2 and like.ndim == 1: fd = fd[:, 0]
            elif fd.ndim == 2:                                                                   # per env AND per planned segment: (B, T) -> (BS, T_); the first
                if fd.shape[0] != BS: fd = fd.repeat_interleave(BS // fd.shape[0], dim=0)      # _fd_offset columns are the context, which get the first length
                T = like.shape[1]; off = int(getattr(self, "_fd_offset", 0)); n = max(T - off, 0)
                planned = torch.cat([fd, fd[:, -1:].expand(BS, max(n - fd.shape[1], 0))], 1)[:, :n]
                out = torch.cat([fd[:, :1].expand(BS, min(off, T)), planned], 1)
                return out.view(BS, *([1] * (like.ndim - 2)), T).expand_as(like) if like.ndim > 2 else out
            fd = fd.reshape(-1)
            if fd.numel() != BS: fd = fd.repeat_interleave(BS // fd.numel())
            return fd.view(BS, *([1] * (like.ndim - 1))).expand_as(like)
        return torch.full_like(like, int(fd))

    def action_effect(self, latent, dur):
        """Delta(u, l): latent (..., latent_dim), dur (...,) in lower steps -> (..., D)."""
        x = torch.cat([latent.float(), (dur.to(latent.dtype).float() / self.seg_d_max)[..., None]], -1)
        return self.delta_net(x.reshape(-1, x.shape[-1])).view(*x.shape[:-1], -1)

    @property
    def level1_segmented(self) -> bool:
        return hasattr(self, "seg_action_dim")

    def action_conditioning(self, act, seg_len=None):
        """Conditioning of the predictor on the actions of each step.
        Ordinary level: action_embed(act).  Segmented level 1: act is (B, T, L, a) env-action blocks padded to L, or the planner's
        flat (B, T, L*a) blocks; the first seg_len[b, t] steps of each block are valid (all L when seg_len is None, i.e. the block
        length is the duration, which is how the planner uses it).  Returns (conditioning, pooled latent, lengths)."""
        if not self.level1_segmented:
            return self.action_embed(act), None, None
        a = self.seg_action_dim
        if act.ndim == 3:
            act = act.reshape(*act.shape[:2], act.shape[-1] // a, a)
        B, T, L, _ = act.shape
        if seg_len is None:
            seg_len = act.new_full((B, T), L, dtype=torch.long)
        valid = torch.arange(L, device=act.device)[None, None] < seg_len.to(act.device)[..., None]            # (B, T, L)
        latent = self.action_encoder(act.float() * valid[..., None].to(act.dtype), ~valid)                        # (B, T, latent)
        cond = self.action_embed(latent) + self.dur_embed((seg_len.to(latent.dtype) / self.seg_d_max)[..., None])
        return cond, latent, seg_len

    def _state_windows(
        self,
        x: torch.Tensor,
        starts: torch.Tensor,
        window_size: int,
    ) -> torch.Tensor:
        """Subsample or chunk a time sequence using full state windows only."""
        if window_size == 1:
            return x.index_select(1, starts)

        offsets = torch.arange(window_size, device=x.device)
        indices = starts[:, None] + offsets[None, :]
        flat = indices.reshape(-1)
        chunks = x.index_select(1, flat)
        return chunks.reshape(x.size(0), starts.numel(), window_size, *x.shape[2:])

    def _action_windows(
        self,
        x: torch.Tensor,
        starts: torch.Tensor,
        state_window_size: int,
        stride: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chunk actions with zero padding.

        The first action in chunk T aligns with the last state in chunk T.
        The returned mask is True for padded positions.
        """
        seq_len = x.size(1)
        action_starts = starts + state_window_size - 1
        offsets = torch.arange(stride, device=x.device)
        indices = action_starts[:, None] + offsets[None, :]
        valid = indices < seq_len
        padding_mask = ~valid
        indices = indices.clamp(max=seq_len - 1)

        flat = indices.reshape(-1)
        chunks = x.index_select(1, flat)
        chunks = chunks.reshape(x.size(0), starts.numel(), stride, *x.shape[2:])

        valid = valid.unsqueeze(0)
        while valid.ndim < chunks.ndim:
            valid = valid.unsqueeze(-1)
        mask = padding_mask.unsqueeze(0).expand(x.size(0), -1, -1)
        return chunks * valid.to(dtype=chunks.dtype), mask

    def _chunk_temporal_info(
        self,
        info: dict,
        key: str,
        stride: int,
        window_size: int,
    ) -> dict:
        stride = int(stride)
        window_size = int(window_size)
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")

        if key not in info:
            raise KeyError(f"Input key '{key}' not found in info")

        ref = info[key]
        if not torch.is_tensor(ref) or ref.ndim < 3:
            raise ValueError(
                f"Expected '{key}' to be a tensor with shape (B, T, ...), "
                f"got {type(ref)} with shape {getattr(ref, 'shape', None)}"
            )

        seq_len = ref.size(1)
        if seq_len < window_size:
            raise ValueError(
                f"Sequence length {seq_len} is shorter than window_size={window_size}"
            )
        starts = torch.arange(0, seq_len - window_size + 1, stride, device=ref.device)
        chunked = dict(info)

        for info_key, value in info.items():
            if not torch.is_tensor(value) or value.ndim < 3:
                continue
            if value.size(0) != ref.size(0) or value.size(1) != seq_len:
                continue

            if info_key == "action":
                action_chunks, action_mask = self._action_windows(
                    value,
                    starts=starts,
                    state_window_size=window_size,
                    stride=stride,
                )
                chunked[info_key] = action_chunks
                chunked["action_mask"] = action_mask
            elif not info_key.startswith("action"):
                chunked[info_key] = self._state_windows(
                    value,
                    starts=starts,
                    window_size=window_size,
                )

        return chunked

    def configure_action_queue(self, queue_size: int = 0) -> None:
        """Configure latent action queue used to initialize planner priors."""
        queue_size = int(queue_size)

        self.action_queue_size = queue_size
        if queue_size == 0:
            self.latent_action_queue = None
            return

        if "latent_action_queue" not in self._buffers:
            self.register_buffer(
                "latent_action_queue", torch.empty(0, 0), persistent=True
            )
        elif self.latent_action_queue is None:
            self._buffers["latent_action_queue"] = torch.empty(0, 0)

        queue = self.latent_action_queue
        if torch.is_tensor(queue) and queue.ndim == 2 and queue.numel() > 0:
            self._buffers["latent_action_queue"] = queue[-queue_size:]

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # latent_action_queue grows during training, so a fresh model's empty (0,0)
        # buffer can't receive a checkpoint's (queue_size, A_emb) tensor under strict
        # load. Resize it to the saved shape before the parent copies into it.
        key = prefix + "latent_action_queue"
        if key in state_dict and "latent_action_queue" in self._buffers:
            saved = state_dict[key]
            self._buffers["latent_action_queue"] = saved.new_empty(saved.shape)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _update_latent_action_queue(self, latent_actions: torch.Tensor) -> None:
        """latent_actions: (B, T, A_emb)"""

        if not self.training or self.action_queue_size <= 0:
            return

        assert latent_actions.ndim == 3, "latent_actions must be (B, T, A_emb)"

        samples = latent_actions[:, 0].detach()

        queue = self.latent_action_queue
        queue_size = int(self.action_queue_size)

        if queue.numel() == 0:
            updated = samples
        else:
            updated = torch.cat(
                [queue.to(device=samples.device, dtype=samples.dtype), samples],
                dim=0,
            )

        self._buffers["latent_action_queue"] = updated[-queue_size:]

    def get_latent_action_queue(self) -> torch.Tensor | None:
        """Return latent action queue, or None if disabled/empty.  Explicit-lower-action levels return their d_max x dim2 queue."""
        q = getattr(self, "explicit_queue", None)
        if torch.is_tensor(q) and q.numel() > 0 and getattr(self, "explicit_mode", None) is not None:
            return q
        queue = getattr(self, "latent_action_queue", None)
        if not torch.is_tensor(queue) or queue.numel() == 0:
            return None

        return queue

    def encode(
        self,
        info,
        key="pixels",
        temporal_stride: int | None = None,
        chunk_temporal_inputs: bool = False,
    ):
        """Encode observations and actions into embeddings.
        info: dict with pixels and action keys
        """
        chunked_state_input = False
        if chunk_temporal_inputs and "seg_len" in info and hasattr(self, "dur_head"):
            return self._encode_segments(info, key)
        if chunk_temporal_inputs:
            if temporal_stride is None:
                temporal_stride = getattr(self, "temporal_stride", 1)
            temporal_window_size = getattr(self, "temporal_window_size", 1)
            chunked_state_input = int(temporal_window_size) > 1

            info = self._chunk_temporal_info(
                info,
                key=key,
                stride=temporal_stride,
                window_size=temporal_window_size,
            )

        B = info[key].size(0)
        encoder_outputs = self.encoder.encode_info(
            info,
            key=key,
            allow_cls_token=not chunked_state_input,
        )
        for output_key, value in encoder_outputs.items():
            info[f"{output_key}_0"] = rearrange(
                value,
                "(b t) ... -> b t ...",
                b=B,
            )

        if "action" in info and self.level1_segmented:
            # segmented level 1: env-action blocks (B, T, L, a) with their lengths; the duration head reads (state, pooled block)
            cond, latent, seg_len = self.action_conditioning(info["action"], info.get("seg_len"))
            info["action_0"], info["seg_latent_0"], info["seg_len_0"] = cond, latent, seg_len
            h = info["embed_0"][:, : cond.shape[1]]
            _c = self.action_embed(latent)[:, : h.shape[1]]
            info["dur_logits_0"] = self.dur_head(torch.cat([h, _c], -1).reshape(-1, h.shape[-1] + _c.shape[-1])).view(B, h.shape[1], -1)
            self._update_latent_action_queue(latent)
            return info

        if "action" in info:
            action_mask = info.get("action_mask")
            if action_mask is None:
                latent_actions = self.action_encoder(info["action"])
            else:
                latent_actions = self.action_encoder(info["action"], action_mask)
            self._update_latent_action_queue(latent_actions)
            info["action_0"] = self.action_embed(latent_actions)

        return info

    def _encode_segments(self, info, key):
        """Segmented upper level: states at the boundaries given by info['seg_len'], masked pooling of each segment's level-1
        action embeddings, duration embedding and duration-head logits. Every other (B, T, ...) stream of the lower level is
        gathered at the same boundaries so the per-level target aliases keep the upper level's length."""
        ref = info[key]; seg_len = info["seg_len"].to(ref.device); B, n = seg_len.shape
        h, c, latent = segment_states_and_actions(self, ref, info["action"], seg_len, self.seg_d_max)
        out = dict(info)
        cum = torch.cat([seg_len.new_zeros(B, 1), seg_len.cumsum(1)], 1)
        for k, v in info.items():
            if not torch.is_tensor(v) or v.ndim < 3 or v.size(0) != B or v.size(1) != ref.size(1) or k == "action" or k == key:
                continue
            if not k.startswith("action"):
                out[k] = torch.gather(v, 1, cum.view(B, n + 1, *([1] * (v.ndim - 2))).expand(B, n + 1, *v.shape[2:]))
        out["embed_0"] = h; out["action_0"] = c; out["seg_latent_0"] = latent; out["seg_len_0"] = seg_len
        out["dur_logits_0"] = self.dur_head(torch.cat([h[:, :-1], self.action_embed(latent)], -1).reshape(B * n, -1)).view(B, n, -1)   # planning-time input: no duration embedding
        self._update_latent_action_queue(latent)
        return out

    def predict(self, emb, act_emb):
        """Predict next state embedding
        emb: (B, T, D)
        act_emb: (B, T, A_emb)
        """
        return self.predictor(emb, act_emb)

    def parallel_unroll(self, emb, act_emb, nsteps):
        """nsteps passes over the band: each pass predicts frames 1..T-1 from the previous pass (the
        encoder band on pass 0, detached after), with ground-truth frame 0 re-injected on the left.
        Returns every pass stacked: (nsteps, B, T, D), aligned with emb.
        """
        T = emb.size(1) - 1
        pred_input = emb[:, :T]
        passes = []
        for _ in range(nsteps):
            predicted = torch.cat([emb[:, :1], self.predict(pred_input, act_emb[:, :T])], dim=1)
            passes.append(predicted)
            pred_input = torch.cat([emb[:, :1], predicted[:, 1:T].detach()], dim=1)
        return torch.stack(passes)

    def rollout(self, info, action_sequence, history_size: int = 1):
        """Rollout the model given an initial info dict and action sequence."""
        if getattr(self, "explicit_mode", None) is not None and "lower_embed_0" in info:
            return self.rollout_explicit(info, action_sequence, history_size)

        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        if "embed_0" not in _init:
            with torch.no_grad():
                _init = self.encode(_init)
        emb = info["embed_0"] = _init["embed_0"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")
        self._fd_offset = act.shape[1]                                                            # context actions: per-segment forced lengths start after them

        HS = history_size
        segmented = hasattr(self, "dur_head") and not self.level1_segmented                # upper level: its head (or force_dur) picks the length
        durs = []

        def embed_actions(act_all):
            """Macro-action conditioning for every action so far; a segmented level adds the duration embedding of the length
            its own head predicts from the state each action leaves from.  A segmented level 1 is conditioned on the planner's
            block itself: the block's length is its duration."""
            if self.level1_segmented:
                return self.action_conditioning(act_all)[0]
            ae = self.action_embed(act_all)
            if not segmented:
                return ae
            T_ = ae.shape[1]
            d = self.predict_duration(emb[:, :T_], ae)                                                # (BS, T_)
            fd = self._forced_dur(d)
            if fd is not None: d = fd                                                                       # control: plan at a chosen duration (scalar or per env)
            if getattr(self, "min_dur", None): d = d.clamp(min=int(self.min_dur))                           # control: floor on head-chosen durations
            durs.append(d[:, -1]) if len(durs) < T_ else None
            self._last_durs = d
            return ae + self.dur_embed((d.to(ae.dtype) / self.seg_d_max)[..., None])

        _zs = os.environ.get("ZSNAP") if segmented else None                                          # Dec 6: planning-time test of the carry / erase account (dump_manpool.py pool of real states)
        _zm = os.environ.get("ZSNAP_MODE", "erase")
        def _zstep(emb_, emb_trunc_, act_trunc_, act_):
            """erase: an imagined state is replaced by its nearest real state before the step (straight-through gradient), so no departure from the real
            states survives a step.  carry (plain model only): next = z + P(c, a) - c with c the nearest real state, so a departure is carried over.
            Both leave the step from a REAL state (the current observation) untouched."""
            if emb_.shape[1] <= H: return None
            if _zm in ("idcut", "idadd"):                                                                  # Dec 6: change ONLY the search's gradient, never an imagined value
                z = emb_trunc_[:, -1:]; p = self.predict(emb_trunc_, act_trunc_)[:, -1:]
                if not getattr(self, "_z_said", False): self._z_said = True; print(f"wplog zsnap: mode {_zm} level {getattr(self, 'level', None)} factored {self.factored}", flush=True)
                if _zm == "idcut":                                                                         # residual: the identity path carries the value but no gradient (z' = sg(z) + eps(z, a))
                    assert self.factored; return self.factored_combine(z.detach(), act_[:, -1:], self._last_durs[:, -1:], p)
                assert not self.factored; return p + (z - z.detach())                                      # plain: same value, plus an identity gradient path
            if not hasattr(self, "_zpool"): self._zpool = torch.as_tensor(torch.load(_zs, map_location="cpu", weights_only=False)["pool"]).float()
            z = emb_trunc_[:, -1:]; pool = self._zpool.to(z.device)
            with torch.no_grad(): c = pool[torch.cdist(z[:, 0].detach().float(), pool).argmin(1)][:, None].to(z.dtype)
            if not getattr(self, "_z_said", False):
                self._z_said = True; print(f"wplog zsnap: mode {_zm} level {getattr(self, 'level', None)} factored {self.factored} pool {tuple(pool.shape)} | distance to the nearest real state: mean {float((z - c).norm(dim=-1).mean()):.2f} | state norm {float(z.norm(dim=-1).mean()):.2f}", flush=True)
            if _zm == "carry":
                assert not self.factored, "carry is for the plain model"
                return z + self.predict(torch.cat([emb_trunc_[:, :-1], c], 1), act_trunc_)[:, -1:] - c
            zin = z + (c - z).detach(); p = self.predict(torch.cat([emb_trunc_[:, :-1], zin], 1), act_trunc_)[:, -1:]
            return self.factored_combine(zin, act_[:, -1:], self._last_durs[:, -1:], p) if self.factored else p

        for t in range(n_steps):
            act_emb = embed_actions(act)
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            pred_emb = _zstep(emb, emb_trunc, act_trunc, act) if _zs else None
            if pred_emb is not None: pass
            else:
                pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
                if self.factored and getattr(self, 'factored_on_embed', False):                                   # Nov 2: level-1 factored: u = embedded action, l = 1
                    pred_emb = self.factored_combine(emb[:, -1:], act_emb[:, -1:], torch.ones(emb.shape[0], 1, device=emb.device, dtype=emb.dtype), pred_emb)
                elif self.factored:
                    pred_emb = self.factored_combine(emb[:, -1:], act[:, -1:], self._last_durs[:, -1:], pred_emb)
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # predict the last state
        act_emb = embed_actions(act)  # (BS, T, A_emb)
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        pred_emb = _zstep(emb, emb_trunc, act_trunc, act) if _zs else None
        if pred_emb is not None: pass
        else:
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
            if self.factored and getattr(self, 'factored_on_embed', False):                                   # Nov 2: level-1 factored: u = embedded action, l = 1
                pred_emb = self.factored_combine(emb[:, -1:], act_emb[:, -1:], torch.ones(emb.shape[0], 1, device=emb.device, dtype=emb.dtype), pred_emb)
            elif self.factored:
                pred_emb = self.factored_combine(emb[:, -1:], act[:, -1:], self._last_durs[:, -1:], pred_emb)
        emb = torch.cat([emb, pred_emb], dim=1)

        pred_rollout = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_embed_0"] = pred_rollout
        if getattr(self, "ppe_lambda", 0.0) > 0 and hasattr(self, "ppe_head"):                           # Nov 15: predicted error of every planned step (PPE penalty)
            ppe_log = self.ppe(emb[:, :-1], act_emb[:, : emb.shape[1] - 1])
            info["predicted_ppe_0"] = rearrange(torch.exp(ppe_log.clamp(max=30.0)), "(b s) t -> b s t", b=B, s=S)
        if (segmented or int(getattr(self, "level", 0)) == int(os.environ.get("OFFCHART_LEVEL", -1))) and os.environ.get("OFFCHART_IDM") and float(os.environ.get("OFFCHART_W", 0)) != 0:   # Nov 26: OFFCHART_LEVEL=2 switches the cost on for an unsegmented level 2 (the authors' own model)      # Nov 25: planner-time cost from the model's own inverse model: per planned step, the error of recovering the macro-action from (state, predicted next state)
            if not hasattr(self, "_oc"):
                _d = torch.load(os.environ["OFFCHART_IDM"], map_location=emb.device, weights_only=False); _g = torch.nn.Sequential(torch.nn.Linear(_d["in"], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, _d["out"])).to(emb.device)
                _g.load_state_dict(_d["g"]); [q.requires_grad_(False) for q in _g.parameters()]; self._oc = (_g.eval(), {k: _d[k].to(emb.device) for k in ("mu_h", "sd_h", "mu_a", "sd_a")}); print(f"off-chart cost: loaded {os.environ['OFFCHART_IDM']}", flush=True)
            _g, _n = self._oc; _h, _p, _a = emb[:, :-1].float(), emb[:, 1:].float(), act.float()
            _e = ((_g(torch.cat([(_h - _n["mu_h"]) / _n["sd_h"], (_p - _h) / _n["sd_h"]], -1)) - (_a - _n["mu_a"]) / _n["sd_a"]) ** 2).mean(-1)
            info["predicted_offchart_0"] = rearrange(_e, "(b s) t -> b s t", b=B, s=S)
        if segmented and os.environ.get("SKILLPRIOR") and float(os.environ.get("SKILLPRIOR_W", 0)) != 0:   # Nov 29: skill prior p(z | state) fitted on the training data (fit_skill_prior.py).  Cost per planned
            if not hasattr(self, "_sp"):                                                                   # action: how far the action is from what the data does in that state, beyond the typical spread (hinge).
                _d = torch.load(os.environ["SKILLPRIOR"], map_location=emb.device, weights_only=False); _g = torch.nn.Sequential(torch.nn.Linear(_d["in"], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 2 * _d["out"])).to(emb.device)
                _g.load_state_dict(_d["g"]); [q.requires_grad_(False) for q in _g.parameters()]; self._sp = (_g.eval(), {k: _d[k].to(emb.device) for k in ("mu_h", "sd_h", "mu_a", "sd_a")}); print(f"skill prior: loaded {os.environ['SKILLPRIOR']}", flush=True)
            _g, _n = self._sp; _za = (act.float() - _n["mu_a"]) / _n["sd_a"]
            if os.environ.get("SKILLPRIOR_UNCOND"): _e = (_za ** 2).mean(-1)                                # control: the same hinge against the overall spread of real actions, ignoring the state
            else:
                _m, _ls = _g(((emb[:, :-1].float() - _n["mu_h"]) / _n["sd_h"]).detach()).chunk(2, -1); _e = (((_za - _m) / _ls.clamp(-4.0, 2.0).exp()) ** 2).mean(-1)
            info["predicted_prior_0"] = rearrange(torch.relu(_e - float(os.environ.get("SKILLPRIOR_TOL", 1.0))), "(b s) t -> b s t", b=B, s=S)
        if segmented and os.environ.get("ACID_IDM") and float(os.environ.get("ACID_LAMBDA", 0)) != 0:      # Dec 22: ACID baseline (acid.py): per planned step, the action that an inverse model of REAL transitions reads from the imagined move, against the planned action
            import acid as _acid; info["predicted_acid_0"] = rearrange(_acid.step_residual(self, emb, act), "(b s) t -> b s t", b=B, s=S)
        if segmented:
            with torch.no_grad():
                d_all = self.predict_duration(emb[:, :-1], self.action_embed(act))                    # (BS, T) length of every planned segment
                fd = self._forced_dur(d_all)
                if fd is not None: d_all = fd
                if getattr(self, "min_dur", None): d_all = d_all.clamp(min=int(self.min_dur))
            info["predicted_dur_0"] = rearrange(d_all, "(b s) t -> b s t", b=B, s=S)

        return info

    def criterion(self, info_dict: dict):
        """Planning cost: MSE between the last cost_last_n predicted embeddings and the goal."""
        pred_emb = info_dict["predicted_embed_0"][:, :, 1:, :]
        cost_last_n = max(1, int(info_dict.get("cost_last_n", 1)))
        cost_window = min(cost_last_n, pred_emb.shape[-2])

        pred_emb = pred_emb[:, :, -cost_window:, :]
        goal_emb = info_dict["goal_embed_0"].expand_as(pred_emb).detach()
        cost = F.mse_loss(pred_emb, goal_emb, reduction="none")

        intermediate_weight = float(info_dict.get("intermediate_cost_weight", 1.0))
        if intermediate_weight != 1.0 and cost.shape[2] > 1:
            weights = cost.new_ones(cost.shape[2])
            weights[:-1] = intermediate_weight
            cost = cost * weights.view(1, 1, -1, 1)

        cost = cost.sum(dim=tuple(range(2, cost.ndim)))
        lam = float(getattr(self, "ppe_lambda", 0.0) or 0.0)
        if lam > 0 and torch.is_tensor(info_dict.get("predicted_ppe_0", None)):
            cost = cost + lam * info_dict["predicted_ppe_0"].sum(-1)                                       # predicted squared error summed along the plan, same units as the goal term
        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        if "goal_embed_0" not in info_dict:
            assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        if "goal_embed_0" not in info_dict:
            _goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
            _goal["pixels"] = _goal["goal"]

            for k in info_dict:
                if k.startswith("goal_"):
                    _goal[k[len("goal_") :]] = _goal.pop(k)

            _goal.pop("action")
            with torch.no_grad():
                _goal = self.encode(_goal)

            # keep the sample axis, (B, 1, T, D): expand_as against (B, S, W, D) is wrong for B > 1
            info_dict["goal_embed_0"] = _goal["embed_0"].unsqueeze(1)

        info_dict = self.rollout(info_dict, action_candidates)

        return self.criterion(info_dict)
