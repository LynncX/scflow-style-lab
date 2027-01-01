"""Contour-Guarded Dual-Path SCFlow (CG-DPFlow): optional non-invasive extension.

Combines SCFlow's global CLIP flow-matching trajectory with spatially-gated
U-Net decoder self-attention Style K/V injection, bell-shaped temporal
scheduling, frequency-decoupled contour anchoring, and staged zero-leakage
guidance.

Design guarantees:
- Strictly separate from SHA-256 frozen ``joint/policy.py``, ``joint/run107.py``,
  ``joint/frozen/config0.json``, ``src/backends/style_fusion.py``,
  ``trainer_module.py``, and ``ddim.py`` (zero edits to any frozen file).
- Pure math/schedule/mask/frequency helpers depend only on NumPy so CPU CI
  verifies all core invariants without PyTorch.
- Runtime UNet/DDIM hooks (``AttentionInjector``, ``DualPathSamplerHook``)
  import PyTorch lazily when activated on a real or mock PyTorch model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# Target decoder self-attention layers on SD2.1-UnCLIP UNetModel (16x16, 32x32, 64x64)
LAYER_PRESETS: Dict[str, Tuple[str, ...]] = {
    "dec_32": (
        "output_blocks.6.1.transformer_blocks.0.attn1",
        "output_blocks.7.1.transformer_blocks.0.attn1",
        "output_blocks.8.1.transformer_blocks.0.attn1",
    ),
    "dec_32_64": (
        "output_blocks.6.1.transformer_blocks.0.attn1",
        "output_blocks.7.1.transformer_blocks.0.attn1",
        "output_blocks.8.1.transformer_blocks.0.attn1",
        "output_blocks.9.1.transformer_blocks.0.attn1",
        "output_blocks.10.1.transformer_blocks.0.attn1",
        "output_blocks.11.1.transformer_blocks.0.attn1",
    ),
    "dec_16_32": (
        "output_blocks.3.1.transformer_blocks.0.attn1",
        "output_blocks.4.1.transformer_blocks.0.attn1",
        "output_blocks.5.1.transformer_blocks.0.attn1",
        "output_blocks.6.1.transformer_blocks.0.attn1",
        "output_blocks.7.1.transformer_blocks.0.attn1",
        "output_blocks.8.1.transformer_blocks.0.attn1",
    ),
    "dec_all": (
        "output_blocks.3.1.transformer_blocks.0.attn1",
        "output_blocks.4.1.transformer_blocks.0.attn1",
        "output_blocks.5.1.transformer_blocks.0.attn1",
        "output_blocks.6.1.transformer_blocks.0.attn1",
        "output_blocks.7.1.transformer_blocks.0.attn1",
        "output_blocks.8.1.transformer_blocks.0.attn1",
        "output_blocks.9.1.transformer_blocks.0.attn1",
        "output_blocks.10.1.transformer_blocks.0.attn1",
        "output_blocks.11.1.transformer_blocks.0.attn1",
    ),
    "dec_64": (
        "output_blocks.9.1.transformer_blocks.0.attn1",
        "output_blocks.10.1.transformer_blocks.0.attn1",
        "output_blocks.11.1.transformer_blocks.0.attn1",
    ),
}

VALID_ATTN_MODES = ("dual_blend", "concat_bias", "kv_replace")
VALID_SCHEDULES = ("constant", "ramp_up", "late_strong", "early_high", "bell", "bell_high", "staged_bell")


def _check_finite(name: str, val: float, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    fv = float(val)
    if not lo <= fv <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {fv}")
    return fv


@dataclass
class DualPathConfig:
    """Validated hyperparameter bundle for Contour-Guarded Dual-Path SCFlow."""

    rho: float = 0.40
    ddim_steps: int = 25
    alpha_early: float = 0.50
    alpha_late: float = 1.45
    alpha_power: float = 1.3
    cfg_early: float = 5.8
    cfg_late: float = 7.6
    cfg_rescale: float = 0.18
    neg_content_adm: float = 0.0
    neg_content_adm_late: float = 0.40
    neg_adm_power: float = 1.4

    use_mask: bool = True
    mask_strength: float = 0.54
    mask_gamma: float = 0.90
    mask_decay_floor: float = 0.22
    anchor_hf_weight: float = 1.45
    anchor_lf_weight: float = 0.48
    anchor_blur_sigma: float = 2.0

    attn_enabled: bool = True
    attn_preset: str = "dec_32_64"
    attn_mode: str = "dual_blend"
    attn_bg_weight: float = 0.96
    attn_edge_weight: float = 0.0
    attn_mask_gamma: float = 1.75
    attn_tau: float = 1.45
    attn_uc_ratio: float = 1.0
    attn_t_start_frac: float = 0.0
    attn_t_end_frac: float = 1.0
    attn_schedule: str = "bell"
    attn_v_dc_debias: float = 0.0

    attn_scale_16: float = 1.0
    attn_scale_32: float = 1.0
    attn_scale_64: float = 1.0

    prompt: str = ""
    negative_prompt: str = "photograph, photorealistic, raw photo, blurry, distorted, watermark"

    def __post_init__(self) -> None:
        self.rho = _check_finite("rho", self.rho, 0.05, 1.0)
        if isinstance(self.ddim_steps, bool) or not isinstance(self.ddim_steps, int) or not 2 <= self.ddim_steps <= 200:
            raise ValueError("ddim_steps must be an int in [2, 200]")
        self.alpha_early = _check_finite("alpha_early", self.alpha_early, 0.0, 2.5)
        self.alpha_late = _check_finite("alpha_late", self.alpha_late, 0.0, 2.5)
        self.alpha_power = _check_finite("alpha_power", self.alpha_power, 0.1, 5.0)
        self.cfg_early = _check_finite("cfg_early", self.cfg_early, 1.0, 20.0)
        self.cfg_late = _check_finite("cfg_late", self.cfg_late, 1.0, 20.0)
        self.cfg_rescale = _check_finite("cfg_rescale", self.cfg_rescale, 0.0, 1.0)
        self.neg_content_adm = _check_finite("neg_content_adm", self.neg_content_adm, 0.0, 1.5)
        if self.neg_content_adm_late >= 0.0:
            self.neg_content_adm_late = _check_finite("neg_content_adm_late", self.neg_content_adm_late, 0.0, 1.5)
        self.neg_adm_power = _check_finite("neg_adm_power", self.neg_adm_power, 0.1, 5.0)
        self.mask_strength = _check_finite("mask_strength", self.mask_strength, 0.0, 1.0)
        self.mask_gamma = _check_finite("mask_gamma", self.mask_gamma, 0.5, 3.0)
        self.mask_decay_floor = _check_finite("mask_decay_floor", self.mask_decay_floor, 0.0, 1.0)
        self.anchor_hf_weight = _check_finite("anchor_hf_weight", self.anchor_hf_weight, 0.0, 2.5)
        self.anchor_lf_weight = _check_finite("anchor_lf_weight", self.anchor_lf_weight, 0.0, 2.5)
        self.anchor_blur_sigma = _check_finite("anchor_blur_sigma", self.anchor_blur_sigma, 0.0, 10.0)
        if self.attn_preset not in LAYER_PRESETS:
            raise ValueError(f"attn_preset must be one of {tuple(LAYER_PRESETS)}, got {self.attn_preset!r}")
        if self.attn_mode not in VALID_ATTN_MODES:
            raise ValueError(f"attn_mode must be one of {VALID_ATTN_MODES}, got {self.attn_mode!r}")
        if self.attn_schedule not in VALID_SCHEDULES:
            raise ValueError(f"attn_schedule must be one of {VALID_SCHEDULES}, got {self.attn_schedule!r}")
        self.attn_bg_weight = _check_finite("attn_bg_weight", self.attn_bg_weight, 0.0, 1.0)
        self.attn_edge_weight = _check_finite("attn_edge_weight", self.attn_edge_weight, 0.0, 1.0)
        self.attn_mask_gamma = _check_finite("attn_mask_gamma", self.attn_mask_gamma, 0.5, 3.0)
        self.attn_tau = _check_finite("attn_tau", self.attn_tau, 0.5, 3.0)
        self.attn_uc_ratio = _check_finite("attn_uc_ratio", self.attn_uc_ratio, 0.0, 1.0)
        self.attn_v_dc_debias = _check_finite("attn_v_dc_debias", self.attn_v_dc_debias, 0.0, 1.0)


# Frozen Round-4 operating points on the CG-DPFlow Pareto frontier (all verified on 20 unseen Holdout pairs)
PRESET_PROFILES: Dict[str, DualPathConfig] = {
    # Maximum style expression (+75.5% Style-Gain over S3_LinearMask; Cubism beats A5)
    "expressive": DualPathConfig(
        rho=0.40, alpha_early=0.70, alpha_late=0.70, alpha_power=1.0,
        cfg_early=6.2, cfg_late=6.2, cfg_rescale=0.0,
        neg_content_adm=0.0, neg_content_adm_late=-1.0,
        use_mask=True, mask_strength=0.32, mask_gamma=1.0,
        anchor_hf_weight=1.0, anchor_lf_weight=1.0,
        attn_enabled=True, attn_preset="dec_32_64", attn_mode="dual_blend",
        attn_bg_weight=0.96, attn_edge_weight=0.0, attn_mask_gamma=1.75,
        attn_tau=1.45, attn_schedule="constant", attn_uc_ratio=1.0,
    ),
    # Balanced Pareto frontier point (Edge-F1 0.760, LPIPS 0.331, +42.5% Style-Gain over S3, 6.14s)
    "balanced": DualPathConfig(
        rho=0.40, alpha_early=0.70, alpha_late=0.70, alpha_power=1.0,
        cfg_early=6.2, cfg_late=6.2, cfg_rescale=0.0,
        neg_content_adm=0.0, neg_content_adm_late=-1.0,
        use_mask=True, mask_strength=0.32, mask_gamma=1.0,
        anchor_hf_weight=1.0, anchor_lf_weight=1.0,
        attn_enabled=True, attn_preset="dec_32_64", attn_mode="dual_blend",
        attn_bg_weight=0.96, attn_edge_weight=0.0, attn_mask_gamma=1.75,
        attn_tau=1.45, attn_schedule="bell", attn_uc_ratio=1.0,
    ),
    # Highest architectural fidelity (Edge-F1 0.802, LPIPS 0.291, +23.7% Style-Gain over S3, 6.13s)
    "fidelity": DualPathConfig(
        rho=0.40, alpha_early=0.50, alpha_late=1.45, alpha_power=1.3,
        cfg_early=5.8, cfg_late=7.6, cfg_rescale=0.18,
        neg_content_adm=0.0, neg_content_adm_late=0.40, neg_adm_power=1.4,
        use_mask=True, mask_strength=0.54, mask_gamma=0.90,
        anchor_hf_weight=1.45, anchor_lf_weight=0.48, anchor_blur_sigma=2.0,
        attn_enabled=True, attn_preset="dec_32_64", attn_mode="dual_blend",
        attn_bg_weight=0.96, attn_edge_weight=0.0, attn_mask_gamma=1.75,
        attn_tau=1.45, attn_schedule="bell", attn_uc_ratio=1.0,
    ),
}


def get_profile(name: str) -> DualPathConfig:
    """Return a fresh copy of a named CG-DPFlow operating preset."""
    if name not in PRESET_PROFILES:
        raise ValueError(f"Unknown CG-DPFlow profile {name!r}; expected one of {tuple(PRESET_PROFILES)}")
    p = PRESET_PROFILES[name]
    return DualPathConfig(**p.__dict__)


def temporal_weight(progress: float, schedule: str = "bell",
                    t_start: float = 0.0, t_end: float = 1.0) -> float:
    """Compute attention temporal gate weight for denoising progress in [0, 1]."""
    p = float(progress)
    if not math.isfinite(p):
        raise ValueError("progress must be finite")
    if schedule not in VALID_SCHEDULES:
        raise ValueError(f"Unknown schedule: {schedule!r}")
    if p < t_start - 1e-6 or p > t_end + 1e-6:
        return 0.0
    span = max(t_end - t_start, 1e-6)
    u = max(0.0, min(1.0, (p - t_start) / span))
    if schedule == "constant":
        return 1.0
    if schedule == "ramp_up":
        return 0.35 + 0.65 * u
    if schedule == "late_strong":
        return 0.20 + 0.80 * (u ** 1.5)
    if schedule == "early_high":
        return 1.0 - 0.55 * u
    if schedule == "bell":
        return 0.35 + 0.65 * math.sin(math.pi * u)
    if schedule == "bell_high":
        return 0.48 + 0.52 * (max(0.0, math.sin(math.pi * u)) ** 0.65)
    if schedule == "staged_bell":
        if u <= 0.05:
            return 0.0
        s = max(0.0, math.sin(math.pi * ((u - 0.05) / 0.95)))
        return 0.18 + 0.82 * (s ** 0.60)
    return 1.0


def scheduled_value(early: float, late: float, progress: float, power: float = 1.0) -> float:
    """Nonlinearly interpolate a scalar guidance parameter from early -> late across progress in [0, 1]."""
    u = max(0.0, min(1.0, float(progress)))
    return float(early + (late - early) * (u ** float(power)))


def asymmetric_spatial_gate(mask: np.ndarray, bg_weight: float = 0.96,
                            edge_weight: float = 0.0, attn_mask_gamma: float = 1.75) -> np.ndarray:
    """Map normalized contour mask M in [0, 1] to attention injection gate g(x) = edge + (bg - edge)*(1 - M^gamma)."""
    _check_finite("bg_weight", bg_weight, 0.0, 1.0)
    _check_finite("edge_weight", edge_weight, 0.0, 1.0)
    _check_finite("attn_mask_gamma", attn_mask_gamma, 0.5, 3.0)
    m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    m_pow = m if attn_mask_gamma == 1.0 else np.power(m, attn_mask_gamma, dtype=np.float32)
    return (edge_weight + (bg_weight - edge_weight) * (1.0 - m_pow)).astype(np.float32)


def _gaussian_blur_2d_np(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Pure-NumPy separable 2D Gaussian blur on [..., H, W] float32 array with reflect padding."""
    if sigma <= 0.0:
        return arr.astype(np.float32, copy=True)
    radius = max(1, int(math.ceil(2.5 * sigma)))
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (coords / float(sigma)) ** 2)
    k = k / np.sum(k)
    x = np.asarray(arr, dtype=np.float32)
    # Blur along W (last axis)
    pad_w = [(0, 0)] * (x.ndim - 1) + [(radius, radius)]
    pw = np.pad(x, pad_w, mode="reflect")
    out_w = np.zeros_like(x)
    w = x.shape[-1]
    for i, kv in enumerate(k):
        out_w += kv * pw[..., i:i + w]
    # Blur along H (second-to-last axis)
    pad_h = [(0, 0)] * (x.ndim - 2) + [(radius, radius), (0, 0)]
    ph = np.pad(out_w, pad_h, mode="reflect")
    out = np.zeros_like(x)
    h = x.shape[-2]
    for i, kv in enumerate(k):
        out += kv * ph[..., i:i + h, :]
    return out


def frequency_decoupled_anchor_np(
    latent: np.ndarray,
    history: np.ndarray,
    weight: np.ndarray,
    hf_weight: float = 1.45,
    lf_weight: float = 0.48,
    blur_sigma: float = 2.0,
) -> np.ndarray:
    """Pure-NumPy frequency-decoupled contour anchoring on [..., H, W] latent arrays.

    Decomposes delta = history - latent into low-frequency tone (Gaussian blur) and
    high-frequency structural edges (residual), weighting them independently so sharp
    architectural edges stay locked while surface tones harmonize with style palettes.
    """
    lat = np.asarray(latent, dtype=np.float32)
    hist = np.asarray(history, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    delta = hist - lat
    if abs(hf_weight - lf_weight) < 1e-6:
        return (lat + delta * (w * float(hf_weight))).astype(np.float32)
    delta_lf = _gaussian_blur_2d_np(delta, blur_sigma)
    delta_hf = delta - delta_lf
    return (lat + w * (float(hf_weight) * delta_hf + float(lf_weight) * delta_lf)).astype(np.float32)


def _gaussian_blur_2d_torch(x, sigma: float):
    import torch
    import torch.nn.functional as F

    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(2.5 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    k1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1d = k1d / k1d.sum()
    c = x.shape[1]
    kx = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    y = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    y = F.conv2d(y, kx, groups=c)
    y = F.pad(y, (0, 0, radius, radius), mode="reflect")
    y = F.conv2d(y, ky, groups=c)
    return y


def _layer_res_scale(name: str, cfg: DualPathConfig) -> float:
    if any(f"output_blocks.{i}." in name for i in (3, 4, 5)):
        return cfg.attn_scale_16
    if any(f"output_blocks.{i}." in name for i in (6, 7, 8)):
        return cfg.attn_scale_32
    if any(f"output_blocks.{i}." in name for i in (9, 10, 11)):
        return cfg.attn_scale_64
    return 1.0


class AttentionInjector:
    """Non-invasive runtime hook over UNet decoder ``attn1`` layers for style K/V capture & gated injection."""

    def __init__(self, unet) -> None:
        self.unet = unet
        self._orig_forwards: Dict[str, object] = {}
        self._modules: Dict[str, object] = {}
        for name, mod in unet.named_modules():
            if name.endswith("attn1") and name.startswith("output_blocks."):
                self._modules[name] = mod
                self._orig_forwards[name] = mod.forward

        self.mode: str = "passthrough"
        self.active_layers: set[str] = set()
        self.step_key: int = 0
        self.progress: float = 0.0
        self.cfg: Optional[DualPathConfig] = None
        self.spatial_mask_96 = None
        self._mask_cache: Dict[Tuple[int, str], object] = {}
        self.style_bank: Dict[int, Dict[str, Tuple[object, object]]] = {}
        self._install()

    def _install(self) -> None:
        for name, mod in self._modules.items():
            orig_fwd = self._orig_forwards[name]

            def make_wrapper(layer_name: str, attn_mod, fallback):
                def wrapped(x, context=None, mask=None):
                    if self.mode == "passthrough" or layer_name not in self.active_layers:
                        return fallback(x, context=context, mask=mask)
                    return self._custom_attn(layer_name, attn_mod, x, context, mask)
                return wrapped

            mod.forward = make_wrapper(name, mod, orig_fwd)

    def uninstall(self) -> None:
        for name, orig_fwd in self._orig_forwards.items():
            self._modules[name].forward = orig_fwd

    def _get_spatial_weights(self, n_tokens: int, device, dtype):
        import torch
        import torch.nn.functional as F

        cfg = self.cfg
        assert cfg is not None
        if self.spatial_mask_96 is None or not cfg.use_mask:
            return torch.full((1, 1, n_tokens, 1), cfg.attn_bg_weight, device=device, dtype=dtype)
        key = (n_tokens, str(device))
        if key not in self._mask_cache:
            side = int(round(math.sqrt(n_tokens)))
            m = F.interpolate(
                self.spatial_mask_96.to(device=device, dtype=torch.float32),
                size=(side, side), mode="bilinear", align_corners=False,
            ).clamp(0.0, 1.0)
            if cfg.attn_mask_gamma != 1.0:
                m = torch.pow(m, cfg.attn_mask_gamma)
            self._mask_cache[key] = m.reshape(1, 1, n_tokens, 1)
        m_flat = self._mask_cache[key]
        w_sp = cfg.attn_edge_weight + (cfg.attn_bg_weight - cfg.attn_edge_weight) * (1.0 - m_flat)
        return w_sp.to(dtype=dtype)

    def _custom_attn(self, layer_name: str, attn, x, context=None, mask=None):
        import torch
        import torch.nn.functional as F

        h = attn.heads
        q = attn.to_q(x)
        ctx = x if context is None else context
        k = attn.to_k(ctx)
        v = attn.to_v(ctx)

        b, n, inner = q.shape
        d = inner // h
        qh = q.view(b, n, h, d).transpose(1, 2)
        kh = k.view(b, k.shape[1], h, d).transpose(1, 2)
        vh = v.view(b, v.shape[1], h, d).transpose(1, 2)

        if self.mode == "record_style":
            step_dict = self.style_bank.setdefault(self.step_key, {})
            step_dict[layer_name] = (
                kh[:1].detach().to(dtype=torch.float16).cpu(),
                vh[:1].detach().to(dtype=torch.float16).cpu(),
            )
            out = F.scaled_dot_product_attention(qh, kh, vh)
            return attn.to_out(out.transpose(1, 2).reshape(b, n, inner))

        cfg = self.cfg
        assert cfg is not None
        step_style = self.style_bank.get(self.step_key)
        tw = temporal_weight(self.progress, cfg.attn_schedule, cfg.attn_t_start_frac, cfg.attn_t_end_frac)
        tw *= _layer_res_scale(layer_name, cfg)
        if step_style is None or layer_name not in step_style or tw <= 1e-6:
            out = F.scaled_dot_product_attention(qh, kh, vh)
            return attn.to_out(out.transpose(1, 2).reshape(b, n, inner))

        ks_cpu, vs_cpu = step_style[layer_name]
        ks = ks_cpu.to(device=qh.device, dtype=qh.dtype)
        vs = vs_cpu.to(device=qh.device, dtype=qh.dtype)
        if ks.shape[0] != b:
            ks = ks.expand(b, -1, -1, -1)
            vs = vs.expand(b, -1, -1, -1)

        if b == 2:
            branch_scale = torch.tensor([cfg.attn_uc_ratio, 1.0], device=qh.device, dtype=qh.dtype).view(2, 1, 1, 1)
        else:
            branch_scale = torch.ones((b, 1, 1, 1), device=qh.device, dtype=qh.dtype)

        o_self = F.scaled_dot_product_attention(qh, kh, vh)
        vs_eff = vs
        if cfg.attn_v_dc_debias > 0.0:
            dc_diff = vs.float().mean(dim=2, keepdim=True) - vh.float().mean(dim=2, keepdim=True)
            vs_eff = (vs.float() - float(cfg.attn_v_dc_debias) * dc_diff).to(dtype=vs.dtype)
        o_style = F.scaled_dot_product_attention(qh, ks, vs_eff, scale=attn.scale * float(cfg.attn_tau))
        w_sp = self._get_spatial_weights(n, qh.device, qh.dtype)
        w = (w_sp * tw * branch_scale).clamp(0.0, 1.0)
        out = (1.0 - w) * o_self + w * o_style
        return attn.to_out(out.transpose(1, 2).reshape(b, n, inner))


class DualPathSamplerHook:
    """Coordinates DDIM inversion history, cached style K/V banks, staged guidance, and frequency anchoring."""

    def __init__(self, module, injector: AttentionInjector) -> None:
        self.module = module
        self.sampler = module.sampler
        self.injector = injector
        self.orig_encode = self.sampler.encode
        self.orig_p_sample = self.sampler.p_sample_ddim
        self.sampler.encode = self.invert
        self.sampler.p_sample_ddim = self.reverse

        self.cfg: DualPathConfig = get_profile("fidelity")
        self.edges: Optional[np.ndarray] = None
        self.p0: Optional[np.ndarray] = None
        self.p1: Optional[np.ndarray] = None
        self.c_np: Optional[np.ndarray] = None
        self.s_np: Optional[np.ndarray] = None
        self.adm_content = None
        self.merge_fn = None

        self.style_cache: Dict[Tuple, Tuple[dict, float]] = {}
        self.history: List[object] = []
        self.mask = None
        self.count: int = 0

    def uninstall(self) -> None:
        self.sampler.encode = self.orig_encode
        self.sampler.p_sample_ddim = self.orig_p_sample

    def precompute_style_bank(
        self,
        style_key: str,
        style_img_path: str,
        t_enc: int,
        ddim_steps: int,
        preset: str,
        negative_prompt: str,
        device,
        H: int = 512,
        W: int = 512,
    ) -> Tuple[dict, float]:
        """Run one-time unconditional DDIM inversion on style image to cache decoder K/V per timestep."""
        import time
        import torch

        cache_id = (style_key, int(t_enc), int(ddim_steps), preset, negative_prompt)
        if cache_id in self.style_cache:
            return self.style_cache[cache_id]

        unclip = self.module.unclip_model
        if unclip.device != device:
            stage_names = ("embedder", "model", "cond_stage_model", "first_stage_model")
            stages = {nm: getattr(unclip, nm) for nm in stage_names}
            try:
                for nm in stages:
                    setattr(unclip, nm, None)
                unclip.to(device)
            finally:
                for nm, st in stages.items():
                    setattr(unclip, nm, st)
            unclip.embedder.cpu()
            unclip.model.cpu()
            unclip.first_stage_model.cpu()
            unclip.cond_stage_model.cpu()

        self.sampler.device = device
        self.sampler.make_schedule(ddim_num_steps=ddim_steps, ddim_eta=0.0, verbose=False)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        unclip.first_stage_model.to(device)
        with torch.no_grad(), torch.autocast("cuda", enabled=device.type == "cuda"):
            z_style = self.module._encode_content_latent(style_img_path, H, W, device)
        unclip.first_stage_model.cpu()

        unclip.cond_stage_model.to(device)
        with torch.no_grad(), torch.autocast("cuda", enabled=device.type == "cuda"):
            uc_txt = unclip.get_learned_conditioning([negative_prompt])
        unclip.cond_stage_model.cpu()

        adm_zero = torch.zeros((1, 1536), device=device, dtype=z_style.dtype)
        inv_c = {"c_crossattn": [uc_txt], "c_adm": adm_zero}

        unclip.model.to(device)
        self.injector.style_bank = {}
        self.injector.active_layers = set(LAYER_PRESETS[preset])
        self.injector.mode = "record_style"

        enc_ts = self.sampler.ddim_timesteps[:t_enc]
        alphas_next = self.sampler.ddim_alphas[:t_enc].to(device)
        alphas = torch.tensor(self.sampler.ddim_alphas_prev[:t_enc], device=device, dtype=alphas_next.dtype)
        x_next = z_style
        try:
            with torch.no_grad(), torch.autocast("cuda", enabled=device.type == "cuda"), unclip.ema_scope():
                for i in range(t_enc):
                    step_t = int(enc_ts[i])
                    self.injector.step_key = step_t
                    t_tensor = torch.full((1,), step_t, device=device, dtype=torch.long)
                    model_out = unclip.apply_model(x_next, t_tensor, inv_c)
                    noise_pred = (
                        unclip.predict_eps_from_z_and_v(x_next, t_tensor, model_out)
                        if unclip.parameterization == "v" else model_out
                    )
                    xt_w = (alphas_next[i] / alphas[i]).sqrt() * x_next
                    wn = alphas_next[i].sqrt() * ((1.0 / alphas_next[i] - 1.0).sqrt() - (1.0 / alphas[i] - 1.0).sqrt()) * noise_pred
                    x_next = xt_w + wn
        finally:
            self.injector.mode = "passthrough"
            unclip.model.cpu()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        bank = self.injector.style_bank
        self.injector.style_bank = {}
        self.style_cache[cache_id] = (bank, dt)
        return bank, dt

    def invert(self, x, c, n, **kwargs):
        import torch
        import torch.nn.functional as F

        cfg = self.cfg
        self.injector._mask_cache = {}
        self.injector.mode = "passthrough"

        _, details = self.orig_encode(x, c, n, return_intermediates=n)
        self.history = [x.clone()] + [h.detach().clone() for h in details["intermediates"]]

        if cfg.use_mask and self.edges is not None:
            e = np.clip(self.edges.astype(np.float32), 0.0, 1.0)
            m96 = torch.as_tensor(e, device=x.device)[None, None]
            self.injector.spatial_mask_96 = m96
            m_lat = F.interpolate(m96, size=x.shape[2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            if cfg.mask_gamma != 1.0:
                m_lat = torch.pow(m_lat, cfg.mask_gamma)
            self.mask = m_lat
        else:
            self.injector.spatial_mask_96 = None
            self.mask = None
        self.count = 0
        return self.history[-1].clone(), None

    def reverse(self, x, c, t, index, **kwargs):
        import torch

        cfg = self.cfg
        total = len(self.history) - 1
        progress = self.count / max(1, total - 1)
        step_t = int(t[0].item())

        c_step = c
        if (abs(cfg.alpha_late - cfg.alpha_early) > 1e-6) and self.merge_fn is not None:
            alpha_t = scheduled_value(cfg.alpha_early, cfg.alpha_late, progress, cfg.alpha_power)
            emb_np = self.merge_fn(self.p0, self.p1, self.c_np, self.s_np, alpha_t)
            emb_t = torch.from_numpy(emb_np).to(device=x.device).reshape(1, 768)
            rng_devs = [x.device] if x.device.type == "cuda" else []
            with torch.random.fork_rng(devices=rng_devs):
                torch.manual_seed(2025)
                adm_t, _ = self.module.make_conditionings_from_embedding(emb_t, noise=0)
            c_step = {"c_crossattn": c["c_crossattn"], "c_adm": adm_t.to(dtype=c["c_adm"].dtype)}

        kw = dict(kwargs)
        if abs(cfg.cfg_late - cfg.cfg_early) > 1e-6:
            kw["unconditional_guidance_scale"] = scheduled_value(cfg.cfg_early, cfg.cfg_late, progress, 1.0)
        if cfg.cfg_rescale > 0.0:
            kw["cfg_rescale"] = float(cfg.cfg_rescale)

        neg_g = cfg.neg_content_adm
        if cfg.neg_content_adm_late >= 0.0:
            neg_g = scheduled_value(cfg.neg_content_adm, cfg.neg_content_adm_late, progress, cfg.neg_adm_power)
        if neg_g > 0.0 and self.adm_content is not None and "unconditional_conditioning" in kw:
            uc_orig = kw["unconditional_conditioning"]
            adm_uc = torch.zeros_like(uc_orig["c_adm"])
            adm_uc[:, :768] = float(neg_g) * self.adm_content[:, :768].to(device=adm_uc.device, dtype=adm_uc.dtype)
            kw["unconditional_conditioning"] = {"c_crossattn": uc_orig["c_crossattn"], "c_adm": adm_uc}

        if cfg.attn_enabled:
            self.injector.cfg = cfg
            self.injector.active_layers = set(LAYER_PRESETS[cfg.attn_preset])
            self.injector.step_key = step_t
            self.injector.progress = progress
            self.injector.mode = "inject"
        else:
            self.injector.mode = "passthrough"

        try:
            latent, clean = self.orig_p_sample(x, c_step, t, index, **kw)
        finally:
            self.injector.mode = "passthrough"

        self.count += 1

        if 0 <= index < total and cfg.use_mask and cfg.mask_strength > 0.0 and self.mask is not None:
            frac = cfg.mask_decay_floor + (1.0 - cfg.mask_decay_floor) * (index / max(1, total - 1))
            w = (self.mask * (cfg.mask_strength * frac)).float()
            hist = self.history[index].float()
            lat_f = latent.float()
            delta = hist - lat_f
            if abs(cfg.anchor_hf_weight - cfg.anchor_lf_weight) < 1e-6:
                lat_out = lat_f + delta * (w * cfg.anchor_hf_weight)
            else:
                delta_lf = _gaussian_blur_2d_torch(delta, cfg.anchor_blur_sigma)
                delta_hf = delta - delta_lf
                lat_out = lat_f + w * (cfg.anchor_hf_weight * delta_hf + cfg.anchor_lf_weight * delta_lf)
            latent = lat_out.to(dtype=latent.dtype)

        return latent, clean
