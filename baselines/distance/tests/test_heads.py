"""Dec 11: tiny-dimension unit tests for the distance heads, the sampler and the planner hook.  CPU, seconds.  WRITTEN, NOT RUN on the Torch
login node (no torch there); the Bursting smoke job runs them first:  python -m pytest -q tests/test_heads.py  (or python tests/test_heads.py)."""
import itertools, os, sys, tempfile
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "patch")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "patch"))   # repo layout / kit layout
import heads as HD


def brute_union(a, b):                                       # measure of a union of intervals [a_j, b_j], by a fine grid
    lo, hi = float(min(a)), float(max(b)); xs = np.linspace(lo, hi, 200001); cov = np.zeros_like(xs, dtype=bool)
    for x0, x1 in zip(a, b): cov |= (xs >= x0) & (xs <= x1)
    return cov.mean() * (hi - lo) if hi > lo else 0.0


def test_iqe_matches_brute_force():
    torch.manual_seed(0); x, y = torch.randn(5, 12), torch.randn(5, 12); dpc = 4
    d = HD.iqe_maxmean(x, y, dpc, torch.tensor(-1.0)); a = torch.sigmoid(torch.tensor(-1.0))
    for r in range(5):
        comp = [brute_union(x[r, i * dpc:(i + 1) * dpc].numpy(), torch.maximum(x[r, i * dpc:(i + 1) * dpc], y[r, i * dpc:(i + 1) * dpc]).numpy()) for i in range(3)]
        want = float(a * max(comp) + (1 - a) * np.mean(comp)); assert abs(float(d[r]) - want) < 1e-3, (r, float(d[r]), want)


def test_iqe_quasimetric():
    torch.manual_seed(1); z = torch.randn(6, 16)
    assert torch.allclose(HD.iqe_maxmean(z, z, 4, torch.tensor(0.3)), torch.zeros(6))
    for i, j, k in itertools.permutations(range(6), 3):
        dij, djk, dik = (float(HD.iqe_maxmean(z[p], z[q], 4, torch.tensor(0.3))) for p, q in ((i, j), (j, k), (i, k)))
        assert dik <= dij + djk + 1e-5


def test_heads_shapes_losses_grads():
    torch.manual_seed(2); D, B = 6, 8; s, sn, g = torch.randn(B, D), torch.randn(B, D), torch.randn(B, D)
    cfgs = {"crl": dict(hidden=(16,), rep=4), "qrl": dict(hidden=(16,), latent=8, proj_hidden=(16,), qdim=16, dim_per_component=4), "hilp": dict(hidden=(16,), rep=4)}
    batches = {"crl": dict(s=s, g_pos=g), "qrl": dict(s=s, s_next=sn, g_rand=g), "hilp": dict(s=s, s_next=sn, g=g, success=torch.zeros(B, dtype=torch.bool))}
    for k, c in cfgs.items():
        h = HD.build_head(k, D, c); loss, info = h.loss(**batches[k]); loss.backward(); assert torch.isfinite(loss), k
        d = h.distance(s[:, None].expand(B, 4, D), g[:, None].expand(B, 4, D)); assert d.shape == (B, 4) and bool((d >= 0).all()), (k, d.shape)
        if k != "crl": assert float(h.distance(s, s).max()) < 1e-2, k                                  # d(s, s) = 0 (HILP: sqrt(1e-6))
        x = s.clone().requires_grad_(True); h.eval().requires_grad_(False); h.distance(x, g).sum().backward(); assert x.grad is not None and float(x.grad.abs().sum()) > 0, k


def test_qrl_lagrange_ascends():
    h = HD.build_head("qrl", 4, dict(hidden=(8,), latent=4, proj_hidden=(8,), qdim=8, dim_per_component=4)); s = torch.randn(16, 4)
    loss, _ = h.loss(s=s, s_next=s + 50.0, g_rand=torch.randn(16, 4)); loss.backward()
    assert float(h.raw_lagrange.grad) < 0                                                              # violated constraint -> lambda grows under descent


def test_save_load_roundtrip():
    h = HD.build_head("hilp", 5, dict(hidden=(8,), rep=3)); h.mu.fill_(0.5)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "h.pt"); torch.save({"kind": "hilp", "din": 5, "head_cfg": dict(hidden=(8,), rep=3), "state_dict": h.state_dict(), "enc_hash": "x"}, p)
        h2, ck = HD.load_head(p, kind="hilp"); x, y = torch.randn(3, 5), torch.randn(3, 5)
        assert torch.allclose(h.eval().distance(x, y), h2.distance(x, y)); assert not any(p.requires_grad for p in h2.parameters())
        try: HD.load_head(p, kind="crl"); assert False, "kind mismatch not caught"
        except AssertionError as e: assert "DISTCOST_KIND" in str(e)


def test_sampler_future_same_episode_same_phase():
    import train_heads as TH
    T = [7, 3, 12]; z = torch.arange(sum(T), dtype=torch.float16)[:, None].repeat(1, 4); off = np.concatenate([[0], np.cumsum(T)])
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.pt"); torch.save({"eps": np.arange(3), "T": np.array(T), "offsets": off, "z": z, "D": 4, "enc_hash": "h"}, p)
        data = TH.Data(p, "cpu"); gen = torch.Generator().manual_seed(0); e, t = data.starts(5000, gen)
        assert bool((t >= 0).all()) and bool((t <= data.T[e] - 3).all())
        f = data.future(e, t, 0.9, gen); assert bool((f > t).all()) and bool((f <= data.T[e] - 1).all()) and bool(((f - t) % 2 == 0).all())
        for kind, cfg in TH.DEF.items():
            b = TH.batch_for(kind, data, 32, cfg, gen); assert all(v.shape[0] == 32 for v in b.values())


def test_hook_block_noop_and_scaling():
    import apply_distcost as AD
    src = "def get_cost(self, cost, pred_for_cost, cost_info):\n" + AD.BLOCK + "        return cost\n"
    ns = {"os": os, "torch": torch}; exec(src, ns); f = ns["get_cost"]
    class S: level = 2
    B, Sn, K, D = 2, 3, 4, 5; pred = torch.randn(B, Sn, K, D); g = torch.randn(B, 1, 1, D); cost = torch.rand(B, Sn)
    for k in ("DISTCOST", "DISTCOST_W", "DISTCOST_ONLY", "DISTCOST_POW", "DISTCOST_KIND", "DISTCOST_LIB"): os.environ.pop(k, None)
    assert torch.equal(f(S(), cost, pred, {"goal_embed_0": g}), cost)                                   # unset -> unchanged
    h = HD.build_head("hilp", D, dict(hidden=(8,), rep=3))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "h.pt"); torch.save({"kind": "hilp", "din": D, "head_cfg": dict(hidden=(8,), rep=3), "state_dict": h.state_dict(), "enc_hash": "x"}, p)
        os.environ.update(DISTCOST=p, DISTCOST_KIND="hilp", DISTCOST_LIB=os.path.join(os.path.dirname(HERE), "heads.py"))
        os.environ["DISTCOST_W"] = "0"; assert torch.equal(f(S(), cost, pred, {"goal_embed_0": g}), cost)          # weight 0 -> unchanged
        os.environ["DISTCOST_W"] = "1"; os.environ["DISTCOST_ONLY"] = "1"
        start = pred.clone(); start[:, :, -1] = start[:, :, 0]                                          # plan end = start: term = start latent cost
        out = f(S(), cost, start, {"goal_embed_0": g}); lat0 = ((start[:, :, 0] - g[..., -1, :]) ** 2).sum(-1)
        assert torch.allclose(out, lat0, rtol=1e-4), (out, lat0)
        os.environ["DISTCOST_ONLY"] = "0"; out2 = f(S(), cost, start, {"goal_embed_0": g}); assert torch.allclose(out2, cost + lat0, rtol=1e-4)
        for k in ("DISTCOST", "DISTCOST_W", "DISTCOST_ONLY", "DISTCOST_KIND", "DISTCOST_LIB"): os.environ.pop(k, None)


if __name__ == "__main__":
    for n, fn in sorted(globals().items()):
        if n.startswith("test_"): fn(); print("ok", n)
    print("ALL TESTS PASSED")
