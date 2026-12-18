"""Training windows from cached latents. Only training-split files are ever passed as training data (DESIGN.md, data rule).

NativeLatents: output of scripts/encode_pusht.py, one SD-VAE latent per ENV STEP (frame), raw actions and proprio per env step, episode
  offsets. The training file holds the four 90-degree rotations of every episode as separate episodes (ID-WM Sec 4.6; encode_pusht.py).
  high level: pairs (s_t, s_{t+Delta*frameskip}) for every t inside an episode (Delta = 5 frameskipped steps = 25 env steps);
  low level: DINO-WM windows of num_hist+1 frames at frameskip spacing starting at any t, with the 5 env actions between consecutive
  frames concatenated (normalised by the training-split mean/std) into one 10-dim action per frame, and the proprio of each frame
  (normalised by the training-split mean/std), as DINO-WM.
VectorCache: an H-JEPA level-1 latent cache (h_jepa l3cache format: emb (N, D) at 5-action-block resolution, eps, T2, offsets); pairs
  (z_t, z_{t+Delta}) with Delta in blocks (the ablation)."""
import torch


class NativeLatents:
    def __init__(self, path, device="cpu"):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.lat = d["lat"].to(device); self.act = d["act"].float().to(device)
        self.off = d["ep_offset"].long().tolist(); self.len = d["ep_len"].long().tolist()
        self.act_mean = d["act_mean"].float().to(device); self.act_std = d["act_std"].float().to(device)
        self.prop = d["prop"].float().to(device) if "prop" in d else None
        self.prop_mean = d["prop_mean"].float().to(device) if "prop_mean" in d else None
        self.prop_std = d["prop_std"].float().to(device) if "prop_std" in d else None
        self.device = device; self.shape = tuple(self.lat.shape[1:]); self.split = d.get("split", "?"); self.source = d.get("source", "?")

    def _starts(self, span):
        """all t with t + span <= ep_end - 1 (frame t+span inside the episode)."""
        st = [torch.arange(o, o + n - span) for o, n in zip(self.off, self.len) if n > span]
        return torch.cat(st).to(self.device) if st else torch.zeros(0, dtype=torch.long, device=self.device)

    def hl_starts(self, delta_env):
        return self._starts(delta_env)

    def hl_batch(self, t, delta_env):
        return self.lat[t].float(), self.lat[t + delta_env].float()

    def ll_starts(self, num_hist, fs):
        return self._starts(num_hist * fs)

    def ll_batch(self, t, num_hist, fs):
        k = torch.arange(num_hist + 1, device=self.device) * fs
        z = self.lat[t[:, None] + k[None]].float()                                          # (B, h+1, C, H, W)
        j = t[:, None, None] + (torch.arange(num_hist, device=self.device) * fs)[None, :, None] + torch.arange(fs, device=self.device)[None, None]
        a = (self.act[j] - self.act_mean) / self.act_std                                     # (B, h, fs, 2)
        a = a.reshape(t.shape[0], num_hist, -1)
        a = torch.cat([a, torch.zeros_like(a[:, :1])], 1)                                   # last frame's action is never used
        if self.prop is None:
            return z, a, None
        p = (self.prop[t[:, None] + k[None]] - self.prop_mean) / self.prop_std                # (B, h+1, proprio_dim)
        return z, a, p


class VectorCache:
    def __init__(self, path, device="cpu"):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.emb = d["emb"].to(device); self.D = int(self.emb.shape[1]); self.device = device
        eps = [int(e) for e in d["eps"]]; T2 = [int(t) for t in d["T2"]]; off = [int(o) for o in d["offsets"][:-1]]
        self.off, self.len = off, T2
        self.mean = self.emb.float().mean(0); self.std = self.emb.float().std(0).clamp_min(1e-3); self.shape = (self.D,)

    def hl_starts(self, delta):
        st = [torch.arange(o, o + n - delta) for o, n in zip(self.off, self.len) if n > delta]
        return torch.cat(st).to(self.device)

    def hl_batch(self, t, delta):
        return self.emb[t].float(), self.emb[t + delta].float()
