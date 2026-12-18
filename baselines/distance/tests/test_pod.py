"""Dec 13: unit tests for the positive-only heads (podreg, podsig) and their sampler. CPU, about a minute. Run in a CPU sbatch job:
python tests/test_pod.py   (HJEPA_CODE points at H-JEPA_official/h_jepa for the SIGReg equivalence check)."""
import os, sys, tempfile
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import heads as HD
import train_heads as TH

TINY = dict(hidden=(32,), latent=16, proj_hidden=(32,), qdim=64, dim_per_component=8)


def toy_cache(d, T=(41, 9, 60, 25), D=4, seed=0):
    """Episodes = noisy straight walks; state index -> position, so true distance is known."""
    g = np.random.default_rng(seed); zs = []
    for L in T:
        start = g.normal(size=D) * 3; dirn = g.normal(size=D); dirn /= np.linalg.norm(dirn)
        zs.append(start + np.arange(L)[:, None] * 0.3 * dirn + 0.01 * g.normal(size=(L, D)))
    z = torch.tensor(np.concatenate(zs), dtype=torch.float16); off = np.concatenate([[0], np.cumsum(T)])
    p = os.path.join(d, "c.pt"); torch.save({"eps": np.arange(len(T)), "T": np.array(T), "offsets": off, "z": z, "D": D, "enc_hash": "h"}, p)
    return p


def test_sampler_positive_only():
    with tempfile.TemporaryDirectory() as d:
        data = TH.Data(toy_cache(d), "cpu"); gen = torch.Generator().manual_seed(0)
        for kind in TH.POD:
            b = TH.batch_pod(data, 20000, TH.DEF[kind], gen); k = b["k"]
            assert set(b) == {"s", "g_pos", "k"}, b.keys()                                              # no random-goal key at all
            assert bool((k >= 1).all())
            share1 = float((k == 1).float().mean()); assert 0.5 <= share1 <= 0.62, share1                # p_k1 0.5 plus uniform draws of 1
            assert int(k.max()) >= 25, int(k.max())                                                    # long range reached (longest episode 60 -> 29)
        # same episode, same phase, exact offset: replay the sampler with the same generator state and check indices
        gen = torch.Generator().manual_seed(1); B = 5000
        g2 = torch.Generator().manual_seed(1); e, t = data.starts(B, g2)
        b = TH.batch_pod(data, B, TH.DEF["podreg"], gen); k = b["k"]
        tg = t + data.K * k; assert bool((tg <= data.T[e] - 1).all())
        assert torch.equal(b["s"], data.at(e, t)) and torch.equal(b["g_pos"], data.at(e, tg))
        assert torch.equal(TH.batch_for("podsig", data, 7, TH.DEF["podsig"], torch.Generator().manual_seed(3))["k"],
                           TH.batch_pod(data, 7, TH.DEF["podsig"], torch.Generator().manual_seed(3))["k"])


def test_sigreg_matches_hjepa():
    sys.path.insert(0, os.environ.get("HJEPA_CODE", "/scratch/js16012/H-JEPA_official/h_jepa"))
    from loss import SIGReg
    x = torch.randn(256, 40) * 1.7 + 0.3
    torch.manual_seed(5); ref = float(SIGReg()(x[None]))
    torch.manual_seed(5); ours = float(HD.sigreg_stat(x))
    assert abs(ref - ours) < 1e-4 * max(1.0, abs(ref)), (ref, ours)
    torch.manual_seed(0); gauss = float(HD.sigreg_stat(torch.randn(1024, 64))); coll = float(HD.sigreg_stat(torch.zeros(1024, 64) + 0.01 * torch.randn(1024, 64)))
    assert coll > 20 * gauss, (gauss, coll)


def test_pod_heads_basic():
    torch.manual_seed(2); D, B = 6, 16; s, g = torch.randn(B, D), torch.randn(B, D); k = torch.randint(1, 9, (B,))
    for kind in TH.POD:
        h = HD.build_head(kind, D, TINY); loss, info = h.loss(s=s, g_pos=g, k=k); loss.backward(); assert torch.isfinite(loss), kind
        d = h.distance(s[:, None].expand(B, 3, D), g[:, None].expand(B, 3, D)); assert d.shape == (B, 3) and bool((d >= 0).all())
        assert float(h.distance(s, s).max()) < 1e-5, kind
        x = s.clone().requires_grad_(True); h.eval().requires_grad_(False); h.distance(x, g).sum().backward(); assert float(x.grad.abs().sum()) > 0
    # triangle inequality holds for the trained parametrisation (IQE)
    h = HD.build_head("podsig", D, TINY); z = torch.randn(5, D)
    for i in range(5):
        for j in range(5):
            for l in range(5):
                assert float(h.distance(z[i], z[l])) <= float(h.distance(z[i], z[j]) + h.distance(z[j], z[l])) + 1e-4


def test_podsig_scale_and_lagrange():
    h = HD.build_head("podsig", 4, dict(TINY, scale_target=50.0))
    a, b = torch.randn(4096, 64), torch.randn(4096, 64)
    r = float((h.dscale * HD.iqe_maxmean(a, b, h.dpc, h.raw_alpha)).mean()); assert abs(r - 50.0) < 2.5, r
    s = torch.randn(32, 4); loss, _ = h.loss(s=s, g_pos=s + 30.0, k=torch.ones(32, dtype=torch.long)); loss.backward()
    assert float(h.raw_lagrange.grad) < 0                                                              # violated upper bound -> lambda grows
    assert "raw_lagrange" not in [n for n, p in h.named_parameters() if any(p is q for q in h.critic_params())]


def test_save_load_roundtrip_pod():
    for kind in TH.POD:
        cfg = dict(TINY, scale_target=33.0) if kind == "podsig" else TINY
        h = HD.build_head(kind, 5, cfg); h.mu.fill_(0.2)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "h.pt"); torch.save({"kind": kind, "din": 5, "head_cfg": cfg, "state_dict": h.state_dict(), "enc_hash": "x"}, p)
            h2, ck = HD.load_head(p, kind=kind); x, y = torch.randn(3, 5), torch.randn(3, 5)
            assert torch.allclose(h.eval().distance(x, y), h2.distance(x, y)); assert not any(q.requires_grad for q in h2.parameters())


def _train_toy(kind, steps=1500):
    from scipy.stats import spearmanr
    with tempfile.TemporaryDirectory() as d:
        data = TH.Data(toy_cache(d), "cpu"); torch.manual_seed(0); gen = torch.Generator().manual_seed(0)
        cfg = dict(TINY, scale_target=60.0) if kind == "podsig" else dict(TINY)
        h = HD.build_head(kind, data.D, cfg); h.mu.copy_(data.z.float().mean(0)); h.sd.copy_(data.z.float().std(0) + 1e-6)
        if kind == "podsig":
            opt = torch.optim.Adam([{"params": h.critic_params(), "lr": 1e-3}, {"params": [h.raw_lagrange], "lr": 1e-2}])
        else:
            opt = torch.optim.Adam(h.parameters(), lr=1e-3)
        for _ in range(steps):
            loss, info = h.loss(**TH.batch_pod(data, 256, TH.DEF[kind], gen)); opt.zero_grad(); loss.backward(); opt.step()
        b = TH.batch_pod(data, 2000, dict(p_k1=0.0), torch.Generator().manual_seed(9))
        with torch.no_grad(): dd = h.distance(b["s"], b["g_pos"])
        return float(spearmanr(dd, b["k"]).correlation), dd, b["k"], info


def test_toy_training_learns_step_count():
    rho, dd, k, info = _train_toy("podreg"); assert rho > 0.9, (rho, info)
    assert abs(float(dd[k == 10].mean()) - 10) < 3, float(dd[k == 10].mean())
    rho, dd, k, info = _train_toy("podsig"); print("podsig toy", rho, info)
    assert rho > 0.5, (rho, info)
    assert float(dd[k >= 20].mean()) > 2 * float(dd[k <= 2].mean()), info                             # not collapsed


if __name__ == "__main__":
    fails = 0
    for n, f in list(globals().items()):
        if n.startswith("test_") and callable(f):
            try: f(); print("PASS", n, flush=True)
            except Exception as ex: fails += 1; print("FAIL", n, repr(ex)[:500], flush=True)
    print("ALL PASS" if not fails else f"{fails} FAILED"); sys.exit(1 if fails else 0)
