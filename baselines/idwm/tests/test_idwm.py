"""CPU unit tests with tiny dimensions (seconds). Run: python -m unittest discover -s tests -v   (from the repo root, in a CPU job).
Tests that need the H-JEPA harness or real weights live in the smoke job, not here."""
import json, os, sys, tempfile, unittest
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from idwm.common import to64_uint8, to_vae_input, EvalPixelTransform, ActionScaler, pusht_success, plan_boundaries, rot_pusht, rot_points, rot_vectors
from idwm.sdvae import AutoencoderKL, convert_state_dict
from idwm.diffusion import Diffusion, ddim_timesteps
from idwm.cdit import CDiT
from idwm.dinowm import LowLevelWM, frame_causal_mask
from idwm.cem import cem
from idwm.models import HighLevel
from idwm.planner import IDWMSolver, plan_high

torch.set_num_threads(2)


class TestPreprocess(unittest.TestCase):
    def test_train_eval_identical(self):
        x = torch.randint(0, 256, (3, 3, 224, 224), dtype=torch.uint8)
        a = to_vae_input(to64_uint8(x)); t = EvalPixelTransform()
        b = torch.stack([t(xi) for xi in x])
        self.assertEqual(tuple(a.shape), (3, 3, 64, 64)); self.assertLessEqual(float((a - b).abs().max()), 1 / 127.5 + 1e-6); self.assertGreater(float((a == b).float().mean()), 0.999)
        self.assertLessEqual(float(a.max()), 1.0); self.assertGreaterEqual(float(a.min()), -1.0)

    def test_scaler_roundtrip(self):
        s = ActionScaler([0.1, -0.2], [2.0, 0.5]); x = np.random.randn(7, 2)
        self.assertTrue(np.allclose(s.inverse_transform(s.transform(x)), x))

    def test_success_rule(self):
        g = np.array([100, 100, 200, 200, 1.0, 0, 0.0])
        self.assertTrue(pusht_success(g + np.array([5, 0, 5, 0, 0.1, 0, 0]), g))
        self.assertFalse(pusht_success(g + np.array([30, 0, 0, 0, 0, 0, 0]), g))
        self.assertFalse(pusht_success(g + np.array([0, 0, 0, 0, 0.5, 0, 0]), g))
        g2 = g.copy(); g2[4] = 0.05; s2 = g.copy(); s2[4] = 2 * np.pi - 0.05
        self.assertTrue(pusht_success(s2, g2))                       # angle wraps

    def test_boundaries(self):
        self.assertEqual(plan_boundaries(1875, 125)[-1], 1875); self.assertEqual(len(plan_boundaries(1875, 125)), 15)
        self.assertEqual(plan_boundaries(90, 125), [90]); self.assertEqual(plan_boundaries(90, 25), [25, 50, 75, 90])


class TestVAE(unittest.TestCase):
    def test_shapes_and_names(self):
        m = AutoencoderKL(block_out_channels=(8, 16, 16, 16), norm_num_groups=4)
        z = m.encode_mean(torch.randn(2, 3, 64, 64)); self.assertEqual(tuple(z.shape), (2, 4, 8, 8))
        self.assertEqual(tuple(m.decode(z).shape), (2, 3, 64, 64))
        keys = set(m.state_dict())
        for k in ["encoder.conv_in.weight", "encoder.down_blocks.0.resnets.0.norm1.weight", "encoder.down_blocks.0.downsamplers.0.conv.weight",
                  "encoder.down_blocks.1.resnets.0.conv_shortcut.weight", "encoder.mid_block.attentions.0.to_q.weight", "encoder.mid_block.attentions.0.to_out.0.weight",
                  "quant_conv.weight", "post_quant_conv.weight", "decoder.up_blocks.0.upsamplers.0.conv.weight", "decoder.up_blocks.3.resnets.2.conv2.weight"]:
            self.assertIn(k, keys)
        self.assertNotIn("encoder.down_blocks.3.downsamplers.0.conv.weight", keys)

    def test_old_attention_names(self):
        sd = {"encoder.mid_block.attentions.0.query.weight": torch.zeros(4, 4, 1, 1), "encoder.mid_block.attentions.0.proj_attn.bias": torch.zeros(4)}
        out = convert_state_dict(sd)
        self.assertIn("encoder.mid_block.attentions.0.to_q.weight", out); self.assertEqual(out["encoder.mid_block.attentions.0.to_q.weight"].ndim, 2)
        self.assertIn("encoder.mid_block.attentions.0.to_out.0.bias", out)


class TestDiffusion(unittest.TestCase):
    def test_schedule(self):
        d = Diffusion(250, 25)
        self.assertAlmostEqual(d.betas[0], 4e-4); self.assertAlmostEqual(d.betas[-1], 0.08)
        self.assertEqual(d.ddim_t, list(range(0, 250, 10)))
        self.assertEqual(ddim_timesteps(50, 50), list(range(50)))

    def test_ddim_recovers_point_mass(self):
        d = Diffusion(250, 25); c = torch.tensor([[0.3, -1.2, 2.0]])
        def eps_oracle(x, t):
            a = torch.as_tensor(d.alphas_cumprod, dtype=torch.float32)[t].view(-1, 1)
            return (x - a.sqrt() * c) / (1 - a).sqrt()
        z = torch.randn(5, 3)
        out = d.ddim(eps_oracle, z); self.assertTrue(torch.allclose(out, c.expand(5, 3), atol=1e-4))

    def test_deterministic(self):
        d = Diffusion(50, 50); f = lambda x, t: 0.1 * x
        z = torch.randn(4, 2); self.assertTrue(torch.equal(d.ddim(f, z), d.ddim(f, z.clone())))


class TestCDiT(unittest.TestCase):
    def test_image_and_vector(self):
        for shape, kw in [((4, 8, 8), dict(patch=1)), ((4, 8, 8), dict(patch=2)), ((16,), dict(n_tok=4))]:
            m = CDiT("tiny", shape, **kw); x = torch.randn(3, *shape)
            kv = m.embed_context(torch.randn(3, *shape)); y = m(x, torch.tensor([0, 5, 9]), kv, torch.tensor([5, 5, 5]))
            self.assertEqual(y.shape, x.shape); self.assertTrue(torch.all(y == 0))       # adaLN-Zero / zero final layer
            tok = m.tok.tokens(x); self.assertTrue(torch.equal(m.tok.untokens(tok), x))

    def test_context_matters_after_training_step(self):
        torch.manual_seed(0); m = CDiT("tiny", (4, 8, 8)); opt = torch.optim.Adam(m.parameters(), 1e-2); d = Diffusion(50, 10)
        s0 = torch.randn(16, 4, 8, 8); s1 = s0.flip(-1)
        for _ in range(30):
            kv = m.embed_context(s0); loss = d.loss(lambda x, t: m(x, t, kv, torch.full((16,), 5)), s1); opt.zero_grad(); loss.backward(); opt.step()
        x = torch.randn(2, 4, 8, 8); t = torch.tensor([10, 10]); dl = torch.full((2,), 5)
        self.assertFalse(torch.allclose(m(x, t, m.embed_context(s0[:2]), dl), m(x, t, m.embed_context(s0[2:4]), dl)))

    def test_nwm_structure(self):
        m = CDiT("tiny", (4, 8, 8)); b = m.blocks[0]
        self.assertEqual(b.adaLN_modulation[-1].out_features, 11 * 32)                 # NWM: 11 modulation vectors (context modulated)
        self.assertIsNotNone(b.cttn.bias_k); self.assertEqual(tuple(m.pos_embed.shape), (2, 64, 32))
        # the context's modulation depends on the diffusion step: change only t, the cross-attention input changes
        torch.manual_seed(0)
        for p_ in m.parameters(): torch.nn.init.normal_(p_, std=0.05)
        ctx = m.embed_context(torch.randn(2, 4, 8, 8)); x = torch.randn(2, 4, 8, 8); dl = torch.full((2,), 5)
        self.assertFalse(torch.allclose(m(x, torch.tensor([1, 1]), ctx, dl), m(x, torch.tensor([200, 200]), ctx, dl)))


class TestLowLevel(unittest.TestCase):
    def test_causal(self):
        torch.manual_seed(0); m = LowLevelWM(num_hist=3, depth=2)
        tok = torch.randn(2, 3, 64, m.width); y1 = m.predict(tok); tok2 = tok.clone(); tok2[:, 2] += 1.0; y2 = m.predict(tok2)
        self.assertTrue(torch.allclose(y1[:, :2], y2[:, :2], atol=1e-5)); self.assertFalse(torch.allclose(y1[:, 2], y2[:, 2]))
        mk = frame_causal_mask(3, 2); self.assertTrue(bool(mk[5, 0])); self.assertFalse(bool(mk[0, 5]))

    def test_widths(self):
        self.assertEqual(LowLevelWM(depth=1).width, 4 + 10 + 10)                                       # Table 12 literal + proprio
        w = LowLevelWM(depth=1, vis_dim=384, heads=16, mlp_dim=2048, dropout=0.1)
        self.assertEqual(w.width, 404)                                                                   # DINO-WM: 384 + 10 + 10
        self.assertEqual(LowLevelWM(depth=1, proprio_dim=0).width, 14)

    def test_rollout_matches_teacher_forcing_first_step(self):
        for kw in (dict(), dict(vis_dim=16), dict(proprio_dim=0)):
            torch.manual_seed(0); m = LowLevelWM(num_hist=3, depth=2, **kw).eval()
            z = torch.randn(2, 4, 4, 8, 8); a = torch.randn(2, 4, 10); p = torch.randn(2, 4, 4)
            P = m.patches(z); pr = p if m.Ep else None
            out, pe = m.rollout(P[:, :3], a[:, :2], a[:, 2:4], pr[:, :3] if pr is not None else None, return_proprio=True)
            tf = m.predict(m.tokens(m.obs_tokens(P[:, :3], pr[:, :3] if pr is not None else None), m.embed_actions(a[:, :3])))[:, -1]
            self.assertEqual(tuple(out.shape), (2, 2, 64, 4)); self.assertTrue(torch.allclose(out[:, 0], m.vis_latent(tf[..., : m.Dv]), atol=1e-5))
            if m.Ep: self.assertTrue(torch.allclose(pe[:, 0], tf[:, 0, m.Dv : m.Dv + m.Ep], atol=1e-5))
            self.assertTrue(torch.isfinite(m.loss(z, a, pr)))

    def test_rollout_window_slides(self):
        torch.manual_seed(0); m = LowLevelWM(num_hist=3, depth=1).eval()
        P = torch.randn(1, 1, 64, 4); out = m.rollout(P, None, torch.randn(1, 6, 10), torch.randn(1, 1, 4))
        self.assertEqual(tuple(out.shape), (1, 6, 64, 4)); self.assertTrue(torch.isfinite(out).all())

    def test_learns(self):
        torch.manual_seed(0); m = LowLevelWM(num_hist=3, depth=1); opt = torch.optim.AdamW(m.parameters(), 5e-3)
        z0 = torch.randn(32, 1, 4, 8, 8); a = torch.randn(32, 4, 10); p = torch.randn(32, 4, 4)
        z = torch.cat([z0 + 0.1 * k * a[:, :1, :4, None, None].sum(2, keepdim=True) for k in range(4)], 1)
        l0 = m.loss(z, a, p, parts=True)[1]["visual"].item()
        for _ in range(150): l = m.loss(z, a, p); opt.zero_grad(); l.backward(); opt.step()
        self.assertLess(m.loss(z, a, p, parts=True)[1]["visual"].item(), 0.8 * l0)


class TestRotation(unittest.TestCase):
    def test_image_and_coordinates_agree(self):
        L = 512.0; W = 64; x, y = 100.0, 300.0                        # a point at world (x, y) -> pixel (row = y, col = x) at 64 px
        img = torch.zeros(1, 1, W, W); img[0, 0, int(y / L * W), int(x / L * W)] = 1.0
        for k in range(4):
            r = torch.rot90(img, k, dims=(2, 3)); row, col = (r[0, 0] == 1).nonzero()[0].tolist()
            xk, yk = rot_points(np.array([x, y]), k)
            self.assertEqual((row, col), (int(yk / L * W), int(xk / L * W)))
            d = rot_vectors(np.array([3.0, 1.0]), k); d0 = rot_points(np.array([x, y]) + np.array([3.0, 1.0]), k) - rot_points(np.array([x, y]), k)
            self.assertTrue(np.allclose(d, d0))                            # vectors rotate like point differences

    def test_rot_pusht(self):
        a, p = rot_pusht(np.array([[1.0, 0.0]]), np.array([[256.0, 256.0, 0.0, 2.0]]), 1)
        self.assertTrue(np.allclose(a, [[0.0, -1.0]])); self.assertTrue(np.allclose(p, [[256.0, 256.0, 2.0, 0.0]]))
        a4, p4 = rot_pusht(np.array([[0.3, -0.7]]), np.array([[10.0, 20.0, 1.0, 2.0]]), 4)
        self.assertTrue(np.allclose(a4, [[0.3, -0.7]])); self.assertTrue(np.allclose(p4, [[10.0, 20.0, 1.0, 2.0]]))


class TestCEM(unittest.TestCase):
    def test_quadratic(self):
        g = torch.Generator().manual_seed(0); target = torch.tensor([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]])
        mu, c = cem(lambda x: ((x - target[:, None]) ** 2).sum(-1), (3,), 2, 300, 30, 30, 1.0, "cpu", g)
        self.assertTrue(torch.allclose(mu, target, atol=0.05)); self.assertEqual(tuple(c.shape), (2,))


class _ToyHigh(torch.nn.Module):
    """G(s, z) = s + 0.5 * z: CEM over noise must find z that moves s to the goal; the regulariser is visible."""
    def step(self, s, z, max_batch=4096): return s + 0.5 * z


class TestPlanner(unittest.TestCase):
    def test_plan_high_reaches_goal(self):
        g = torch.Generator().manual_seed(0); s = torch.zeros(2, 4); goal = torch.tensor([[2.0, 0, 0, 0], [0, -2.0, 1.0, 0]])
        sub, c = plan_high(_ToyHigh(), s, goal, H_hi=5, n_samples=200, topk=20, iters=20, alpha=2.0, generator=g)
        self.assertEqual(tuple(sub.shape), (2, 5, 4)); self.assertLess(float((sub[:, -1] - goal).norm(dim=-1).max()), 0.5)

    def test_regulariser(self):
        Z = torch.tensor([3.0, -2.5, 1.0, 0.0]); self.assertAlmostEqual(float((Z.abs() - 2).clamp_min(0).pow(1).mean()), 0.375)

    def _solver(self, mode="idwm", flat_h=5, rh=5):
        torch.manual_seed(0)
        net = CDiT("tiny", (4, 8, 8)); high = HighLevel(net, Diffusion(50, 5), 5)
        low = LowLevelWM(num_hist=3, depth=1).eval()
        enc = lambda x: torch.nn.functional.avg_pool2d(x, 8)[:, :3].repeat(1, 2, 1, 1)[:, :4]
        r = dict(mode=mode, n_samples=8, topk=2, iters=2, seed=0, device="cpu", amp=False, flat_horizon=flat_h)
        s = IDWMSolver(r, high=high, low=low, encoder=enc, prop_stats=(torch.full((4,), 256.0), torch.full((4,), 100.0)))

        class Box: shape = (3, 2); low = -np.ones((3, 2)); high = np.ones((3, 2))
        class PC: action_block = 5; receding_horizon = rh
        s.configure(action_space=Box(), n_envs=3, config=PC()); return s

    def _info(self, B=3, T=3):
        return {"pixels": torch.rand(B, T, 3, 64, 64) * 2 - 1, "goal": torch.rand(B, T, 3, 64, 64) * 2 - 1,
                "proprio": np.random.rand(B, T, 4) * 500, "goal_proprio": np.random.rand(B, T, 4) * 500}

    def test_state_machine(self):
        s = self._solver(); calls = 0
        for st in range(0, 250, 25):
            out = s(self._info(), steps_taken=st, eval_budget=1875); calls += 1
            self.assertEqual(tuple(out["actions"].shape), (3, 5, 10))
        hl = [("hl_cost" in r) for r in s.solve_records]
        self.assertEqual(hl, [True, False, False, False, False, True, False, False, False, False])   # one high-level plan per 5 subgoals
        self.assertEqual(s.solve_records[-1]["hl_plans"], [2, 2, 2])

    def test_protocol_stop(self):
        s = self._solver()
        for st in range(0, 125, 25): s(self._info(), steps_taken=st, eval_budget=1875)
        s.raw_success = np.array([True, False, False])                 # env 0 successful at the plan boundary
        out = s(self._info(), steps_taken=125, eval_budget=1875)
        self.assertEqual(s.solve_records[-1]["active"], 2); self.assertTrue(torch.all(out["actions"][0] == 0))
        s.raw_success = np.array([False, True, False])                 # mid-plan: ignored (checked only after a full plan)
        s(self._info(), steps_taken=150, eval_budget=1875); self.assertEqual(s.solve_records[-1]["active"], 2)

    def test_flat_and_reset(self):
        s = self._solver("flat")
        for st in (0, 25, 50): s(self._info(), steps_taken=st, eval_budget=90)
        self.assertTrue(all("hl_cost" not in r for r in s.solve_records))
        s(self._info(), steps_taken=0, eval_budget=90); self.assertEqual(s._st["k"], 0)

    def test_flat_table7_and_executed_history(self):
        s = self._solver("flat", flat_h=25, rh=25)
        out = s(self._info(), steps_taken=0, eval_budget=1875); self.assertEqual(tuple(out["actions"].shape), (3, 25, 10))
        self.assertTrue(torch.equal(s._st["past"], out["actions"][:, 23:25].to(s._st["past"].device)))   # last two EXECUTED blocks
        s2 = self._solver("flat", flat_h=25, rh=5)                                                       # harness executes only 5
        out2 = s2(self._info(), steps_taken=0, eval_budget=1875)
        self.assertTrue(torch.equal(s2._st["past"], out2["actions"][:, 3:5]))

    def test_flat_cost_uses_proprio(self):
        s = self._solver("flat"); captured = {}
        import idwm.planner as pl
        orig = pl.plan_low
        def spy(fn, b, H, A, target, **kw):
            captured["target"] = target; captured["end"] = fn(torch.zeros(b, 2, H, A)); return orig(fn, b, H, A, target, **kw)
        pl.plan_low = spy
        try: s(self._info(), steps_taken=0, eval_budget=90)
        finally: pl.plan_low = orig
        self.assertEqual(captured["target"].shape[-1], 4 * 64 + 10); self.assertEqual(captured["end"].shape[-1], 4 * 64 + 10)

    def test_history_padding_dropped(self):
        s = self._solver()
        s(self._info(), steps_taken=0, eval_budget=90)          # only the current frame is valid at step 0
        s(self._info(), steps_taken=25, eval_budget=90)         # all three frames (15, 20, 25) valid


class TestProtocolMetrics(unittest.TestCase):
    def test_boundary_vs_per_step(self):
        from protocol_metrics import summarise
        g = [100, 100, 200, 200, 0, 0, 0]; far = [0, 0, 0, 0, 3, 0, 0]
        tr0 = [far] * 60 + [g] * 10 + [far] * 21                       # touches the goal mid-plan only (steps 60-69)
        tr1 = [far] * 80 + [g] * 11                                    # at the goal from step 80 to the end (90)
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "chunks"))
            json.dump({"episode_successes": [True, True], "trace_state": [tr0, tr1], "goal_state": [g, g], "solve_records": []}, open(os.path.join(d, "chunks", "tasks_000-002.json"), "w"))
            s = summarise(d, 90, 25)
        self.assertEqual(s["per_step_success_rate"], 100.0); self.assertEqual(s["plan_boundary"], [False, True])


if __name__ == "__main__":
    unittest.main()
