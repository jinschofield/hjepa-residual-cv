"""Shared pieces: pixel preprocessing (identical in training and evaluation), action scaling, the Push-T success rule.

Preprocessing (ID-WM Sec 4.6: "Observations (3x64x64 images) are encoded into 4x8x8 latents using a pretrained Stable Diffusion VAE"):
the dataset and the evaluation environment both render 224x224 RGB. Both paths go through `to64_uint8` (antialiased bilinear
resize, then rounding to uint8) and `to_vae_input` ([-1, 1]), so a frame from the HDF5 file and the same frame rendered by the env
produce the same VAE input (batched vs per-frame resampling can differ by one uint8 level at rare .5 rounding ties)."""
import math
import numpy as np
import torch
import torch.nn.functional as F

IMG = 64
FRAMESKIP = 5          # ID-WM Table 11 (PushT frameskip 5) = H-JEPA action_block 5
LATENT_SCALE = 0.18215 # SD-VAE scaling factor (as in LDM, DiT and NWM)


def to64_uint8(x):
    """x: uint8 (N, 3, H, W) tensor -> uint8 (N, 3, 64, 64)."""
    if x.shape[-1] == IMG and x.shape[-2] == IMG:
        return x
    y = F.interpolate(x.float(), size=(IMG, IMG), mode="bilinear", antialias=True, align_corners=False)
    return y.round().clamp(0, 255).to(torch.uint8)


def to_vae_input(x):
    """uint8 (N, 3, 64, 64) -> float (N, 3, 64, 64) in [-1, 1]."""
    return x.float() / 127.5 - 1.0


class EvalPixelTransform:
    """Per-frame transform handed to WorldModelPolicy (it calls transform(tv_tensors.Image (3, H, W) uint8))."""

    def __call__(self, img):
        x = torch.as_tensor(img)
        if x.dtype != torch.uint8:
            x = (x.float() * (255.0 if x.max() <= 1.0 else 1.0)).round().clamp(0, 255).to(torch.uint8)
        return to_vae_input(to64_uint8(x[None]))[0]


class ActionScaler:
    """sklearn StandardScaler look-alike (transform / inverse_transform on (..., 2) numpy), from the training split's statistics."""

    def __init__(self, mean, std):
        self.mean_ = np.asarray(mean, dtype=np.float64).reshape(-1)
        self.scale_ = np.asarray(std, dtype=np.float64).reshape(-1)
        self.var_ = self.scale_ ** 2
        self.n_features_in_ = int(self.mean_.shape[0])

    def transform(self, x):
        return (np.asarray(x) - self.mean_) / self.scale_

    def inverse_transform(self, x):
        return np.asarray(x) * self.scale_ + self.mean_


def pusht_success(state, goal_state):
    """The env's own rule (stable_worldmodel/envs/pusht/env.py eval_state): ||(agent xy, block xy) - goal|| < 20 and block angle within pi/9.
    state, goal_state: (..., 7) arrays (a stacked history axis is reduced to its last entry by the caller). Returns a bool array."""
    s = np.asarray(state, dtype=np.float64); g = np.asarray(goal_state, dtype=np.float64)
    pos = np.linalg.norm(g[..., :4] - s[..., :4], axis=-1)
    ang = np.abs(g[..., 4] - s[..., 4]); ang = np.minimum(ang, 2 * np.pi - ang)
    return (pos < 20) & (ang < np.pi / 9)


SUCCESS_FNS = {"pusht": pusht_success}

# ---------------------------------------------------------------- 90-degree rotation augmentation (ID-WM Sec 4.6)
# Push-T renders world (x, y) in [0, 512]^2 to image column = x, row = y (pygame, positive_y_is_up = False; the env transposes the
# surfarray to (row, col)). torch.rot90(img, k, dims=(-2, -1)) turns the image k quarter turns; one turn maps pixel (row, col) to
# (W-1-col, row), i.e. world (x, y) -> (y, L - x) with L = 512, and any 2-d vector (dx, dy) -> (dy, -dx). Actions (relative agent-target
# offsets) and velocities are vectors; agent positions are points.
PUSHT_L = 512.0


def rot_points(xy, k, L=PUSHT_L):
    """xy (..., 2) world points -> the same points after k counter-clockwise image quarter turns."""
    xy = np.asarray(xy, dtype=np.float64).copy()
    for _ in range(int(k) % 4):
        xy = np.stack([xy[..., 1], L - xy[..., 0]], -1)
    return xy


def rot_vectors(v, k):
    """v (..., 2) world vectors -> rotated with the image (k quarter turns)."""
    v = np.asarray(v, dtype=np.float64).copy()
    for _ in range(int(k) % 4):
        v = np.stack([v[..., 1], -v[..., 0]], -1)
    return v


def rot_pusht(action, proprio, k):
    """Push-T action (N, 2) and proprio (N, 4) = (agent xy, agent velocity) rotated with the image by k quarter turns."""
    a = rot_vectors(action, k)
    p = np.concatenate([rot_points(np.asarray(proprio)[..., :2], k), rot_vectors(np.asarray(proprio)[..., 2:4], k)], -1)
    return a.astype(np.float32), p.astype(np.float32)


def last_step(x):
    """(n_envs, T, d) stacked history -> (n_envs, d); (n_envs, d) unchanged."""
    x = np.asarray(x)
    return x[:, -1] if x.ndim >= 3 else x


def plan_boundaries(budget, plan_len):
    """Env steps after which ID-WM checks success: the end of every fully executed plan, plus the end of the budget."""
    b = list(range(plan_len, budget + 1, plan_len))
    if not b or b[-1] != budget:
        b.append(budget)
    return b
