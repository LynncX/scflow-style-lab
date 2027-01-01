import math
import unittest

import numpy as np

from dual_path import (
    LAYER_PRESETS,
    PRESET_PROFILES,
    AttentionInjector,
    DualPathConfig,
    asymmetric_spatial_gate,
    frequency_decoupled_anchor_np,
    get_profile,
    scheduled_value,
    temporal_weight,
)

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class DualPathMathTests(unittest.TestCase):
    def test_config_validation_rejects_invalid_bounds(self):
        cfg = DualPathConfig()
        self.assertEqual(cfg.attn_preset, "dec_32_64")
        self.assertEqual(cfg.attn_schedule, "bell")
        for kw in (
            dict(rho=0.0),
            dict(rho=1.2),
            dict(rho=float("nan")),
            dict(ddim_steps=1),
            dict(ddim_steps=True),
            dict(attn_preset="bad_preset"),
            dict(attn_mode="bad_mode"),
            dict(attn_schedule="bad_sched"),
            dict(attn_bg_weight=1.5),
            dict(attn_mask_gamma=0.2),
            dict(attn_tau=0.1),
            dict(attn_v_dc_debias=-0.1),
            dict(mask_strength=1.5),
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                DualPathConfig(**kw)

    def test_preset_profiles_and_copy_isolation(self):
        for name in ("expressive", "balanced", "fidelity"):
            p = get_profile(name)
            self.assertEqual(p.attn_preset, "dec_32_64")
            self.assertTrue(p.attn_enabled)
            self.assertEqual(p.rho, 0.40)
        p1 = get_profile("fidelity")
        p1.rho = 0.50
        self.assertAlmostEqual(PRESET_PROFILES["fidelity"].rho, 0.40)
        with self.assertRaises(ValueError):
            get_profile("nonexistent")

    def test_temporal_weight_schedules(self):
        self.assertAlmostEqual(temporal_weight(0.0, "constant"), 1.0)
        self.assertAlmostEqual(temporal_weight(1.0, "constant"), 1.0)
        # Bell is symmetric around 0.5 and peaks at 1.0
        self.assertAlmostEqual(temporal_weight(0.0, "bell"), 0.35, places=6)
        self.assertAlmostEqual(temporal_weight(0.5, "bell"), 1.00, places=6)
        self.assertAlmostEqual(temporal_weight(1.0, "bell"), 0.35, places=6)
        self.assertAlmostEqual(temporal_weight(0.2, "bell"), temporal_weight(0.8, "bell"), places=6)
        # Staged bell zeroes step 0 and peaks mid-stage
        self.assertEqual(temporal_weight(0.0, "staged_bell"), 0.0)
        self.assertGreater(temporal_weight(0.5, "staged_bell"), 0.95)
        # Ramp up is strictly increasing
        vals = [temporal_weight(x / 4.0, "ramp_up") for x in range(5)]
        self.assertTrue(all(a < b for a, b in zip(vals, vals[1:])))
        # Out-of-window returns 0
        self.assertEqual(temporal_weight(0.1, "constant", t_start=0.2, t_end=0.8), 0.0)
        self.assertEqual(temporal_weight(0.9, "constant", t_start=0.2, t_end=0.8), 0.0)
        with self.assertRaises(ValueError):
            temporal_weight(float("nan"), "bell")

    def test_scheduled_value_nonlinear_endpoints(self):
        self.assertAlmostEqual(scheduled_value(0.50, 1.45, 0.0, 1.3), 0.50)
        self.assertAlmostEqual(scheduled_value(0.50, 1.45, 1.0, 1.3), 1.45)
        # Power > 1 keeps mid-value below linear midpoint (protects early steps)
        lin_mid = scheduled_value(0.50, 1.45, 0.5, 1.0)
        pow_mid = scheduled_value(0.50, 1.45, 0.5, 1.3)
        self.assertLess(pow_mid, lin_mid)

    def test_asymmetric_spatial_gate_behavior(self):
        m = np.array([[0.0, 0.3, 0.7, 1.0]], dtype=np.float32)
        g_lin = asymmetric_spatial_gate(m, bg_weight=0.96, edge_weight=0.0, attn_mask_gamma=1.0)
        g_asym = asymmetric_spatial_gate(m, bg_weight=0.96, edge_weight=0.0, attn_mask_gamma=1.75)
        self.assertAlmostEqual(float(g_asym[0, 0]), 0.96, places=6)
        self.assertAlmostEqual(float(g_asym[0, 3]), 0.0, places=6)
        # Higher attn_mask_gamma opens up intermediate textures (0 < M < 1) to style injection
        self.assertGreater(float(g_asym[0, 1]), float(g_lin[0, 1]))
        self.assertGreater(float(g_asym[0, 2]), float(g_lin[0, 2]))

    def test_frequency_decoupled_anchor_separates_hf_and_lf(self):
        rng = np.random.default_rng(2025)
        lat = np.zeros((1, 4, 32, 32), dtype=np.float32)
        # Construct history = constant DC offset (1.0) + checkerboard high-frequency edge (+-1.0)
        yy, xx = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
        checker = (((yy + xx) % 2) * 2 - 1).astype(np.float32)
        hist = np.ones((1, 4, 32, 32), dtype=np.float32) + checker[None, None]
        w = np.full((1, 1, 32, 32), 0.5, dtype=np.float32)

        # Full-band (hf == lf == 1.0) must match exact linear anchor
        full = frequency_decoupled_anchor_np(lat, hist, w, hf_weight=1.0, lf_weight=1.0, blur_sigma=2.0)
        np.testing.assert_allclose(full, lat + (hist - lat) * w, atol=1e-5)

        # Frequency-decoupled (hf=1.45, lf=0.48) preserves high-freq amplitude > full-band
        # while lowering DC mean shift < full-band
        dec = frequency_decoupled_anchor_np(lat, hist, w, hf_weight=1.45, lf_weight=0.48, blur_sigma=2.0)
        self.assertLess(abs(float(dec.mean())), abs(float(full.mean())))
        self.assertAlmostEqual(float(dec.mean()), 0.5 * 0.48, places=2)
        hf_energy_dec = float(np.std(dec - dec.mean()))
        hf_energy_full = float(np.std(full - full.mean()))
        self.assertGreater(hf_energy_dec, hf_energy_full * 1.35)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in CPU-only CI")
class DualPathTorchHookTests(unittest.TestCase):
    def _make_mock_unet(self):
        class DummyAttn(nn.Module):
            def __init__(self, dim=16, heads=2):
                super().__init__()
                self.heads = heads
                self.scale = (dim // heads) ** -0.5
                self.to_q = nn.Linear(dim, dim, bias=False)
                self.to_k = nn.Linear(dim, dim, bias=False)
                self.to_v = nn.Linear(dim, dim, bias=False)
                self.to_out = nn.Sequential(nn.Linear(dim, dim))

            def forward(self, x, context=None, mask=None):
                q = self.to_q(x)
                c = x if context is None else context
                k = self.to_k(c)
                v = self.to_v(c)
                b, n, d = q.shape
                hd = d // self.heads
                qh = q.view(b, n, self.heads, hd).transpose(1, 2)
                kh = k.view(b, k.shape[1], self.heads, hd).transpose(1, 2)
                vh = v.view(b, v.shape[1], self.heads, hd).transpose(1, 2)
                out = torch.nn.functional.scaled_dot_product_attention(qh, kh, vh)
                return self.to_out(out.transpose(1, 2).reshape(b, n, d))

        class TinyUNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.output_blocks = nn.ModuleList([nn.ModuleList() for _ in range(12)])
                for idx in (6, 7, 8, 9, 10, 11):
                    tb = nn.Module()
                    tb.attn1 = DummyAttn(dim=16, heads=2)
                    st = nn.Module()
                    st.transformer_blocks = nn.ModuleList([tb])
                    self.output_blocks[idx] = nn.ModuleList([nn.Identity(), st])

        torch.manual_seed(0)
        return TinyUNet().eval()

    def test_attention_injector_record_inject_and_uninstall(self):
        unet = self._make_mock_unet()
        layer_name = LAYER_PRESETS["dec_32_64"][0]
        target_mod = unet.output_blocks[6][1].transformer_blocks[0].attn1

        x_content = torch.randn(2, 16, 16)
        x_style = torch.randn(1, 16, 16) * 2.0 + 1.5
        with torch.no_grad():
            ref_out = target_mod(x_content)

        inj = AttentionInjector(unet)
        # Passthrough matches original bit-for-bit
        with torch.no_grad():
            pass_out = target_mod(x_content)
        torch.testing.assert_close(pass_out, ref_out)

        # Record style K/V at step 100
        inj.mode = "record_style"
        inj.active_layers = {layer_name}
        inj.step_key = 100
        with torch.no_grad():
            _ = target_mod(x_style)
        self.assertIn(100, inj.style_bank)
        self.assertIn(layer_name, inj.style_bank[100])

        # Inject with edge mask = 1 everywhere -> weight == edge_weight == 0 -> output equals ref_out
        cfg = get_profile("fidelity")
        inj.cfg = cfg
        inj.mode = "inject"
        inj.progress = 0.5
        inj.spatial_mask_96 = torch.ones(1, 1, 8, 8)
        inj._mask_cache = {}
        with torch.no_grad():
            edge_locked = target_mod(x_content)
        torch.testing.assert_close(edge_locked, ref_out, atol=1e-5, rtol=1e-5)

        # Inject with background mask = 0 everywhere -> output shifts significantly toward style
        inj.spatial_mask_96 = torch.zeros(1, 1, 8, 8)
        inj._mask_cache = {}
        with torch.no_grad():
            bg_stylized = target_mod(x_content)
        self.assertGreater(float((bg_stylized - ref_out).abs().mean().item()), 0.05)

        # Clean uninstall restores original forward
        inj.uninstall()
        with torch.no_grad():
            restored = target_mod(x_content)
        torch.testing.assert_close(restored, ref_out)


if __name__ == "__main__":
    unittest.main()
