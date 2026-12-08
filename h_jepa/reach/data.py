"""Windows from a level-1 latent cache: emb (N, D) fp16 states at 5-action-block resolution, act (N, D) the action embedding of the block
taken at each step (the authors' predictor predicts emb[t+1] from emb[..t], act[..t]). All tensors are returned float32 on `device`."""
import torch

class LatentCache:
    def __init__(self, path, device):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.eps = [int(e) for e in d["eps"]]; self.T = {int(e): int(t) for e, t in zip(d["eps"], d["T2"])}
        self.off = {int(e): int(o) for e, o in zip(d["eps"], d["offsets"][:-1])}
        self.emb = d["emb"].to(device); self.act = d["act"].to(device); self.device = device; self.D = int(self.emb.shape[1])
        self.mean = self.emb.float().mean(0); self.std = self.emb.float().std(0).clamp_min(1e-3)

    def window_starts(self, span, step=1, max_n=None, seed=0):
        items = [self.off[e] + s for e in self.eps for s in range(0, self.T[e] - span + 1, step)]
        st = torch.tensor(items, device=self.device, dtype=torch.long)
        if max_n is not None and len(st) > max_n:
            g = torch.Generator().manual_seed(seed); st = st[torch.randperm(len(st), generator=g)[:max_n].to(self.device)]
        return st

    def gather(self, starts, span):
        idx = starts[:, None] + torch.arange(span, device=self.device)[None]
        return self.emb[idx].float(), self.act[idx].float()

    def predictor_windows(self, starts, H, K, with_hist_acts=False):
        """-> hist (B, H, D) states z_{s..s+H-1}, acts (B, K, D) action embeddings a_{s+H-1 .. s+H+K-2}, future (B, K, D) states z_{s+H .. s+H+K-1}
        [, hist_acts (B, H-1, D) the actions a_{s .. s+H-2} that produced the history states after the first]."""
        emb, act = self.gather(starts, H + K)
        if with_hist_acts: return emb[:, :H], act[:, H - 1 : H - 1 + K], emb[:, H:], act[:, : H - 1]
        return emb[:, :H], act[:, H - 1 : H - 1 + K], emb[:, H:]

    def pair_windows(self, starts, delta):
        """-> z_t (B, D), z_{t+delta} (B, D), and every state in between (B, delta, D) for reachability proxies."""
        emb, _ = self.gather(starts, delta + 1)
        return emb[:, 0], emb[:, delta], emb[:, 1:]
