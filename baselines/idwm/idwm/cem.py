"""Cross-entropy method as in DINO-WM's planner (which ID-WM uses at both levels; Alg. 2; Table 10: Num Samples 300, Top-k 30,
Opt Steps 30, Var Scale 1). Per iteration: sample N ~ N(mu, sigma^2) (the first sample is the current mean, as in DINO-WM), score,
refit mu, sigma to the top-k. Returns the final mean (DINO-WM returns mu, not the best sample) and the cost of the final mean."""
import torch


@torch.no_grad()
def cem(cost_fn, shape, B, n_samples=300, topk=30, iters=30, var_scale=1.0, device="cpu", generator=None, init_mean=None, log=None):
    """cost_fn(x: (B, N, *shape)) -> (B, N) costs. Returns mu (B, *shape), cost of mu (B,)."""
    mu = torch.zeros(B, *shape, device=device) if init_mean is None else init_mean.clone()
    sigma = var_scale * torch.ones(B, *shape, device=device)
    for it in range(iters):
        x = mu[:, None] + sigma[:, None] * torch.randn(B, n_samples, *shape, device=device, generator=generator)
        x[:, 0] = mu
        c = cost_fn(x)
        idx = torch.topk(c, topk, dim=1, largest=False).indices
        el = torch.gather(x, 1, idx.view(B, topk, *([1] * len(shape))).expand(B, topk, *shape))
        mu, sigma = el.mean(1), el.std(1)
        if log is not None: log.append(float(c.min(1).values.mean()))
    return mu, cost_fn(mu[:, None])[:, 0]
