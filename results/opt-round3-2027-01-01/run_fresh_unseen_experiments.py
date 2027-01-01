#!/usr/bin/env python3
"""Round-3 Independent Unseen Campus GPU Benchmark (RTX 4060).

Zero-leakage test set: 8 fresh CSU campus photos (csu_08/16/19/28/31/32/34/39)
excluded from BOTH joint-2026-12-28 (24 photos) AND the earlier 8-scene set.

Experiment A (48 images = 8 unseen pairs x 6 single-factor arms):
  S0_A5_Base           : rho=0.60 (15 steps), alpha=0.40, no mask
  S1_ShallowRho        : rho=0.40 (10 steps), alpha=0.40, no mask
  S2_HighAlpha         : rho=0.40 (10 steps), alpha=0.70, no mask
  S3_LinearMask        : rho=0.40 (10 steps), alpha=0.70, linear mask M (s=0.32)
  S4_SharpMask         : rho=0.40 (10 steps), alpha=0.70, sharp mask M^1.5 (s=0.32)
  S5_MaskedLatentStyle : S4 + background-only (1-M^1.5) latent style moment align (beta=0.18)

Experiment B (64 images = 16 unseen pairs x 4 Euler budgets):
  Frozen joint/frozen/config0.json calibration (zero re-fitting!) + exact joint/policy.py
  on all 8 fresh unseen photos x {cubism, drip} = 16 unseen pairs, comparing:
  orig_joint (K) vs orig_equal_budget_random vs inverted (5-K) vs inverted_equal_budget_random.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("XFORMERS_DISABLED", "1")

import clip
import kornia.metrics as km
import lpips
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, sobel

REPO_ROOT = Path(r"D:\Computer_Vision\scflow-style-lab")
PKG_ROOT = REPO_ROOT / "third_party" / "scflow_pkg"
CKPT_PATH = REPO_ROOT / "ckpts" / "scflow_last.ckpt"
UNCLIP_PATH = REPO_ROOT / "ckpts" / "sd21-unclip-l.ckpt"
STAGE_JOINT = Path(r"D:\Computer_Vision\output\opt_round3_20270101\repo_stage\joint")
OUT_ROOT = Path(r"D:\Computer_Vision\output\opt_round3_20270101\gpu_fresh_unseen")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(PKG_ROOT / "scflow"))
sys.path.insert(0, str(STAGE_JOINT))
from scflow.trainer_module import TrainerModuleSCFlow
import policy as joint_policy
from experimental_policy import allocate_inverted, sharpen_mask

FRESH_PHOTOS = ["08", "16", "19", "28", "31", "32", "34", "39"]
STYLES = {
    "cubism": REPO_ROOT / "assets/image_samples/cubism_02316.png",
    "drip": REPO_ROOT / "assets/image_samples/drip_09728.png",
}

EXP_A_CASES = [
    ("csu_08_cubism", "08", "cubism"),
    ("csu_19_cubism", "19", "cubism"),
    ("csu_31_cubism", "31", "cubism"),
    ("csu_34_cubism", "34", "cubism"),
    ("csu_16_drip",   "16", "drip"),
    ("csu_28_drip",   "28", "drip"),
    ("csu_32_drip",   "32", "drip"),
    ("csu_39_drip",   "39", "drip"),
]

NEG_PROMPT = "photograph, photorealistic, raw photo, blurry, distorted, watermark"
CFG_SCALE = 6.2
DDIM_STEPS = 25


def photo_path(pid: str) -> Path:
    return REPO_ROOT / f"dataset/csu_campus_v1/content/csu_{pid}.png"


def unit_np(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def cos_np(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def merge_slerp_ortho(p0: np.ndarray, p1: np.ndarray, c: np.ndarray, s: np.ndarray, alpha: float) -> np.ndarray:
    n0, n1 = float(np.linalg.norm(p0)), float(np.linalg.norm(p1))
    u0, u1 = unit_np(p0), unit_np(p1)
    ct = max(-1.0, min(1.0, float(np.dot(u0, u1))))
    th = math.acos(ct)
    avg_n = 0.5 * (n0 + n1)
    u_m = unit_np(0.5 * (u0 + u1)) if th < 1e-4 else unit_np((math.sin(0.5 * th) / math.sin(th)) * (u0 + u1))
    u_c, u_s = unit_np(c), unit_np(s)
    s_perp = unit_np(u_s - float(np.dot(u_s, u_c)) * u_c)
    u_out = unit_np(u_m + alpha * s_perp)
    return (u_out * avg_n).astype(np.float32)


def _canny_scipy(y: np.ndarray, sigma: float = 1.0, low: float = 0.10, high: float = 0.20) -> np.ndarray:
    """Pure NumPy/SciPy Canny edge detector matching skimage.feature.canny(sigma=1, 0.10, 0.20)."""
    sm = gaussian_filter(y, sigma=sigma, mode="reflect")
    gx = sobel(sm, axis=1, mode="reflect") / 4.0
    gy = sobel(sm, axis=0, mode="reflect") / 4.0
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    # Non-maximum suppression
    nms = np.zeros_like(mag)
    p = np.pad(mag, 1, mode="edge")
    d0 = ((ang < 22.5) | (ang >= 157.5))
    d45 = ((ang >= 22.5) & (ang < 67.5))
    d90 = ((ang >= 67.5) & (ang < 112.5))
    d135 = ((ang >= 112.5) & (ang < 157.5))
    c0 = (mag >= p[1:-1, :-2]) & (mag >= p[1:-1, 2:])
    c45 = (mag >= p[:-2, 2:]) & (mag >= p[2:, :-2])
    c90 = (mag >= p[:-2, 1:-1]) & (mag >= p[2:, 1:-1])
    c135 = (mag >= p[:-2, :-2]) & (mag >= p[2:, 2:])
    keep = (d0 & c0) | (d45 & c45) | (d90 & c90) | (d135 & c135)
    nms[keep] = mag[keep]
    # Hysteresis thresholding
    strong = nms >= high
    weak = (nms >= low) & (~strong)
    edges = strong.copy()
    for _ in range(16):
        grown = binary_dilation(edges, structure=np.ones((3, 3), dtype=bool)) & weak
        if not np.any(grown & (~edges)):
            break
        edges |= grown
    return edges


def official_ref_maps(img_path: Path):
    """Centered 768px crop -> 512px bilinear + Canny edge + sigma=1.5 blurred luma."""
    with Image.open(img_path) as image:
        crop = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (768, 768), method=Image.Resampling.LANCZOS)
        rgb = np.asarray(crop.resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float64)
    y = np.einsum("hwc,c->hw", rgb, [0.299, 0.587, 0.114]) / 255.0
    edge = _canny_scipy(y, sigma=1.0, low=0.10, high=0.20)
    return gaussian_filter(y, sigma=1.5, mode="reflect"), edge


def official_edge_f1_blur_ssim(ref_maps, gen_path: Path) -> tuple[float, float]:
    """Tolerance-3px Canny Edge-F1 + blurred-luma SSIM."""
    with Image.open(gen_path) as image:
        rgb = np.asarray(image.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float64)
    y = np.einsum("hwc,c->hw", rgb, [0.299, 0.587, 0.114]) / 255.0
    actual = _canny_scipy(y, sigma=1.0, low=0.10, high=0.20)
    blur_y = gaussian_filter(y, sigma=1.5, mode="reflect")
    source, expected = ref_maps
    n, m = int(expected.sum()), int(actual.sum())
    if n and m:
        prec = float(np.mean(distance_transform_edt(~expected)[actual] <= 3))
        rec = float(np.mean(distance_transform_edt(~actual)[expected] <= 3))
    else:
        prec = rec = float(n == m)
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    t_src = torch.from_numpy(source.astype(np.float32))[None, None]
    t_gen = torch.from_numpy(blur_y.astype(np.float32))[None, None]
    b_ssim = float(km.ssim(t_src, t_gen, window_size=11).mean().item())
    return f1, b_ssim


def load_rgb01(path: Path, device) -> torch.Tensor:
    with Image.open(path) as raw:
        im = ImageOps.fit(ImageOps.exif_transpose(raw).convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)


class GuardedHook:
    """Supports both exact joint/policy.py anchoring and optional background-only latent AdaIN."""

    def __init__(self, sampler):
        self.orig_encode = sampler.encode
        self.orig_p_sample = sampler.p_sample_ddim
        sampler.encode = self.invert
        sampler.p_sample_ddim = self.reverse
        self.edges = None
        self.strength = 0.0
        self.decay_floor = 0.22
        self.style_lat_stats = None  # optional (mean, std) per channel for bg-only latent alignment
        self.style_lat_beta = 0.0
        self.history = []
        self.mask = None
        self.count = 0

    def invert(self, x, c, n, **kwargs):
        _, details = self.orig_encode(x, c, n, return_intermediates=n)
        self.history = [x.clone()] + [h.detach().clone() for h in details["intermediates"]]
        if self.edges is not None:
            m = torch.as_tensor(self.edges, device=x.device)[None, None]
            self.mask = F.interpolate(m, size=x.shape[2:], mode="bilinear", align_corners=False)
        else:
            self.mask = None
        self.count = 0
        return self.history[-1].clone(), None

    def reverse(self, x, c, t, index, **kwargs):
        latent, clean = self.orig_p_sample(x, c, t, index, **kwargs)
        total = len(self.history) - 1
        self.count += 1
        if 0 <= index < total:
            # 1) Optional gentle background-only latent style moment alignment on early denoising
            if self.style_lat_beta > 0.0 and self.style_lat_stats is not None and self.mask is not None and index >= total // 2:
                s_mean, s_std = self.style_lat_stats
                lf = latent.float()
                g_mean = lf.mean(dim=(2, 3), keepdim=True)
                g_std = lf.std(dim=(2, 3), keepdim=True).clamp_min(1e-4)
                aligned = (lf - g_mean) / g_std * s_std + s_mean
                bg_w = (1.0 - self.mask.float()).clamp(0.0, 1.0) * (self.style_lat_beta * (index / max(1, total - 1)))
                latent = (lf * (1.0 - bg_w) + aligned * bg_w).to(dtype=latent.dtype)
            # 2) Contour protection anchor (exact joint/policy.py formula)
            if self.strength > 0.0 and self.mask is not None:
                frac = self.decay_floor + (1.0 - self.decay_floor) * (index / max(1, total - 1))
                w = (self.mask * (self.strength * frac)).to(dtype=latent.dtype)
                latent = latent + (self.history[index].to(dtype=latent.dtype) - latent) * w
        return latent, clean


def eval_equal_budget_random(per_pair_arms: dict, keys: list, step_map: dict, metrics: list[str]) -> dict[str, float]:
    n = len(keys)
    counts = Counter(step_map.values())
    out = {"avg_steps": round(sum(s * c for s, c in counts.items()) / n, 4)}
    for m in metrics:
        out[m] = round(
            sum(
                (counts[s] / n) * (sum(per_pair_arms[k][f"fixed{s}"][m] for k in keys) / n)
                for s in (1, 2, 3, 4)
                if counts[s]
            ),
            4,
        )
    return out


def eval_policy_selection(per_pair_arms: dict, keys: list, step_map: dict, metrics: list[str]) -> dict[str, float]:
    n = len(keys)
    out = {"avg_steps": round(sum(step_map[k] for k in keys) / n, 4)}
    for m in metrics:
        out[m] = round(sum(per_pair_arms[k][f"fixed{step_map[k]}"][m] for k in keys) / n, 4)
    return out


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[round3-gpu] Device={device}", flush=True)

    cal_cfg = json.loads((STAGE_JOINT / "frozen" / "config0.json").read_text(encoding="utf-8"))
    calibration = cal_cfg["calibration"]

    # 1. Encode CLIP features + exact structure masks + official ref_maps
    clip_model, clip_preprocess = clip.load("ViT-L/14", device=device)
    clip_model.eval()

    def enc_clip(p: Path) -> np.ndarray:
        with Image.open(p) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        with torch.no_grad():
            return clip_model.encode_image(clip_preprocess(im).unsqueeze(0).to(device)).float().cpu().numpy()[0]

    photo_info = {}
    for pid in FRESH_PHOTOS:
        pp = photo_path(pid)
        c_np = enc_clip(pp)
        with Image.open(pp) as im:
            detail, edges = joint_policy.structure(im)
        ref_maps = official_ref_maps(pp)
        photo_info[pid] = dict(path=pp, c=c_np, detail=detail, edges=edges, ref_maps=ref_maps)

    style_info = {}
    for sname, sp in STYLES.items():
        style_info[sname] = dict(path=sp, s=enc_clip(sp))

    clip_model.cpu()
    torch.cuda.empty_cache()

    # 2. Load SCFlow + SD2.1-UnCLIP ONCE
    cfg_dir = PKG_ROOT / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name in ("v2-1-stable-unclip-l-inference.yaml", "ViT-L-14_stats.th"):
        src = PKG_ROOT / name
        if src.exists():
            (cfg_dir / name).write_bytes(src.read_bytes())
    infer_cfg = OmegaConf.load(PKG_ROOT / "inference.yaml")
    cwd = os.getcwd()
    os.chdir(PKG_ROOT)
    try:
        module = TrainerModuleSCFlow(
            fm_cfg=infer_cfg.model.fm, test_vis=True, unclip_ckpt=str(UNCLIP_PATH),
            val_step_num=2, n_intermediates=0, reverse_inference=False,
        )
        ckpt_obj = torch.load(str(CKPT_PATH), map_location="cpu", mmap=True)
        module.load_state_dict(ckpt_obj["state_dict"], strict=False)
        del ckpt_obj
    finally:
        os.chdir(cwd)
    module.eval()

    # Precompute VAE latent stats for the 2 style images (for S5 masked latent style alignment)
    module.unclip_model.first_stage_model.to(device)
    for sname, sdict in style_info.items():
        with Image.open(sdict["path"]) as raw:
            im = ImageOps.fit(raw.convert("RGB"), (768, 768), method=Image.Resampling.LANCZOS)
        arr = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            z_s = module.unclip_model.get_first_stage_encoding(module.unclip_model.encode_first_stage(arr)).float()
        sdict["lat_stats"] = (z_s.mean(dim=(2, 3), keepdim=True).detach(), z_s.std(dim=(2, 3), keepdim=True).clamp_min(1e-4).detach())
    module.unclip_model.first_stage_model.cpu()
    torch.cuda.empty_cache()

    # Precompute Flow trajectories for ALL 16 pairs (both Midpoint-2 for Exp A and Euler 1..4 + v0 gap for Exp B!)
    module.model.to(device)
    pair_flow = {}
    for pid in FRESH_PHOTOS:
        for sname in ("cubism", "drip"):
            key = f"csu_{pid}_{sname}"
            c_np = photo_info[pid]["c"]
            s_np = style_info[sname]["s"]
            ct = torch.from_numpy(c_np).to(device=device, dtype=module.dtype).reshape(1, 1, 768)
            st = torch.from_numpy(s_np).to(device=device, dtype=module.dtype).reshape(1, 1, 768)
            x = torch.cat([ct, st], dim=-1)
            # Midpoint 2-step for Exp A
            module.val_step_num = 2
            torch.manual_seed(2025)
            with torch.no_grad():
                pred_mid = module.predict_forward(x, ode_method="midpoint")
            p0_mid = pred_mid[0, 0, :768].float().cpu().numpy()
            p1_mid = pred_mid[0, 0, 768:].float().cpu().numpy()

            # Exact joint/policy.py Euler 1..4 + frozen calibration allocation for Exp B
            def velocity(t_val, v_in):
                return module.model.ode_fn(torch.tensor(t_val, dtype=torch.float32, device=device), v_in)

            with torch.no_grad():
                v0 = velocity(0.0, x)
                a1, b1 = (x + v0).float().chunk(2, dim=-1)
                gap = float((2.0 * (a1 - b1).norm() / (a1.norm() + b1.norm()).clamp_min(1e-8)).item())
                euler_eps = {}
                for k in (1, 2, 3, 4):
                    yk = joint_policy.integrate(x, v0, velocity, k)
                    euler_eps[k] = (yk[0, 0, :768].float().cpu().numpy(), yk[0, 0, 768:].float().cpu().numpy())

            dist = 1.0 - cos_np(c_np, s_np)
            signals = [photo_info[pid]["detail"], dist, gap]
            std_rule = joint_policy.allocate(signals, calibration)
            inv_rule = allocate_inverted(signals, calibration)
            pair_flow[key] = dict(
                pid=pid, style=sname, mid=(p0_mid, p1_mid), euler=euler_eps,
                signals=signals, std_steps=std_rule["steps"], inv_steps=inv_rule["steps"],
                s_norm=std_rule["features"]["structure"], score=std_rule["score"],
                orig_style_cos=cos_np(c_np, s_np),
            )
            print(f"[FLOW] {key}: S={std_rule['features']['structure']:.2f} d={dist:.3f} g={gap:.3f} -> std_K={std_rule['steps']} inv_K={inv_rule['steps']}", flush=True)

    module.model.cpu()
    torch.cuda.empty_cache()

    guard = GuardedHook(module.sampler)

    # =========================================================================
    # EXPERIMENT A: Strict Single-Factor Ablation on 8 Fresh Unseen Pairs
    # =========================================================================
    exp_a_dir = OUT_ROOT / "expA_single_factor"
    exp_a_arms = [
        "S0_A5_Base",
        "S1_ShallowRho",
        "S2_HighAlpha",
        "S3_LinearMask",
        "S4_SharpMask",
        "S5_MaskedLatentStyle",
    ]
    exp_a_out = {arm: {} for arm in exp_a_arms}
    print("\n=== RUNNING EXPERIMENT A (8 fresh unseen pairs x 6 single-factor arms = 48 imgs) ===", flush=True)
    for arm in exp_a_arms:
        (exp_a_dir / arm).mkdir(parents=True, exist_ok=True)
        for cid, pid, sname in EXP_A_CASES:
            pf = pair_flow[cid]
            pi = photo_info[pid]
            si = style_info[sname]
            out_p = exp_a_dir / arm / f"{cid}.png"
            meta_p = exp_a_dir / arm / f"{cid}.json"
            if out_p.exists() and meta_p.exists():
                m_prev = json.loads(meta_p.read_text(encoding="utf-8"))
                exp_a_out[arm][cid] = dict(path=out_p, dec_s=m_prev["dec_s"], rho=m_prev["rho"], alpha=m_prev["alpha"])
                print(f"[ExpA/{arm}] {cid} CACHED ({m_prev['dec_s']:.1f}s)", flush=True)
                continue

            guard.style_lat_stats = None
            guard.style_lat_beta = 0.0
            guard.decay_floor = 0.22

            if arm == "S0_A5_Base":
                rho, alpha, guard.edges, guard.strength = 0.60, 0.40, None, 0.0
            elif arm == "S1_ShallowRho":
                rho, alpha, guard.edges, guard.strength = 0.40, 0.40, None, 0.0
            elif arm == "S2_HighAlpha":
                rho, alpha, guard.edges, guard.strength = 0.40, 0.70, None, 0.0
            elif arm == "S3_LinearMask":
                rho, alpha, guard.edges, guard.strength = 0.40, 0.70, pi["edges"], 0.32
            elif arm == "S4_SharpMask":
                rho, alpha, guard.edges, guard.strength = 0.40, 0.70, sharpen_mask(pi["edges"], 1.5), 0.32
            elif arm == "S5_MaskedLatentStyle":
                rho, alpha, guard.edges, guard.strength = 0.40, 0.70, sharpen_mask(pi["edges"], 1.5), 0.32
                guard.style_lat_stats = si["lat_stats"]
                guard.style_lat_beta = 0.18

            target_t = torch.from_numpy(merge_slerp_ortho(*pf["mid"], pi["c"], si["s"], alpha)).to(device).reshape(1, 768)
            torch.manual_seed(2025)
            torch.cuda.manual_seed_all(2025)
            torch.cuda.synchronize(device)
            td0 = time.perf_counter()
            module.get_sample_to_vis(
                target_t, path=str(out_p), device=device, output_size=512,
                ddim_steps=DDIM_STEPS, scale=CFG_SCALE, prompt="", negative_prompt=NEG_PROMPT,
                sampler_type="ddim", use_ddim_inv=True, content_image_path=str(pi["path"]),
                sdedit_strength=rho,
            )
            torch.cuda.synchronize(device)
            dec_s = time.perf_counter() - td0
            guard.history = []
            guard.mask = None
            exp_a_out[arm][cid] = dict(path=out_p, dec_s=dec_s, rho=rho, alpha=alpha)
            meta_p.write_text(json.dumps(dict(dec_s=dec_s, rho=rho, alpha=alpha)), encoding="utf-8")
            print(f"[ExpA/{arm}] {cid} {dec_s:.1f}s", flush=True)

    # =========================================================================
    # EXPERIMENT B: Independent Out-of-Sample Validation of 5-K (16 unseen pairs x 4 budgets = 64 imgs)
    # =========================================================================
    exp_b_dir = OUT_ROOT / "expB_inverted_independent"
    exp_b_out = {}
    print("\n=== RUNNING EXPERIMENT B (16 fresh unseen pairs x 4 Euler budgets = 64 imgs) ===", flush=True)
    guard.style_lat_stats = None
    guard.style_lat_beta = 0.0
    guard.decay_floor = 0.22
    for k in (1, 2, 3, 4):
        (exp_b_dir / f"fixed{k}").mkdir(parents=True, exist_ok=True)
    for key, pf in pair_flow.items():
        pi = photo_info[pf["pid"]]
        si = style_info[pf["style"]]
        depth = joint_policy.direction_steps(pf["s_norm"])
        rho = depth / float(DDIM_STEPS)
        strength = joint_policy.blend_strength(pf["s_norm"])
        exp_b_out[key] = {}
        for k in (1, 2, 3, 4):
            out_p = exp_b_dir / f"fixed{k}" / f"{key}.png"
            meta_p = exp_b_dir / f"fixed{k}" / f"{key}.json"
            if out_p.exists() and meta_p.exists():
                m_prev = json.loads(meta_p.read_text(encoding="utf-8"))
                exp_b_out[key][f"fixed{k}"] = dict(path=out_p, **m_prev)
                continue
            guard.edges = pi["edges"]
            guard.strength = strength
            target_t = torch.from_numpy(merge_slerp_ortho(*pf["euler"][k], pi["c"], si["s"], 0.50)).to(device).reshape(1, 768)
            torch.manual_seed(2025)
            torch.cuda.manual_seed_all(2025)
            torch.cuda.synchronize(device)
            td0 = time.perf_counter()
            module.get_sample_to_vis(
                target_t, path=str(out_p), device=device, output_size=512,
                ddim_steps=DDIM_STEPS, scale=CFG_SCALE, prompt="", negative_prompt=NEG_PROMPT,
                sampler_type="ddim", use_ddim_inv=True, content_image_path=str(pi["path"]),
                sdedit_strength=rho,
            )
            torch.cuda.synchronize(device)
            dec_s = time.perf_counter() - td0
            guard.history = []
            guard.mask = None
            meta_rec = dict(dec_s=dec_s, depth=depth, rho=rho, strength=strength)
            meta_p.write_text(json.dumps(meta_rec), encoding="utf-8")
            exp_b_out[key][f"fixed{k}"] = dict(path=out_p, **meta_rec)
        print(f"[ExpB] {key} done (std_K={pf['std_steps']}, inv_K={pf['inv_steps']}, D={depth})", flush=True)

    del module
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # 3. FULL EVALUATION (Official Edge-F1, Blur-SSIM, LPIPS-Alex, CLIP-Style/Gain/Content)
    # =========================================================================
    clip_model.to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    def eval_image(pid: str, sname: str, gen_path: Path, dec_s: float) -> dict:
        pi = photo_info[pid]
        si = style_info[sname]
        g_np = enc_clip(gen_path)
        c01 = load_rgb01(pi["path"], device)
        g01 = load_rgb01(gen_path, device)
        with torch.no_grad():
            lp_v = float(lpips_fn(c01 * 2 - 1, g01 * 2 - 1).item())
        f1_v, bssim_v = official_edge_f1_blur_ssim(pi["ref_maps"], gen_path)
        c_style = cos_np(g_np, si["s"])
        s_gain = c_style - cos_np(pi["c"], si["s"])
        c_cont = cos_np(g_np, pi["c"])
        return dict(
            edge_f1=f1_v, blur_ssim=bssim_v, lpips=lp_v,
            clip_content=c_cont, clip_style=c_style, style_gain=s_gain, dec_s=dec_s,
        )

    M_KEYS = ["edge_f1", "blur_ssim", "lpips", "clip_content", "clip_style", "style_gain", "dec_s"]

    # Score Experiment A
    res_a = {}
    for arm in exp_a_arms:
        cases_res = []
        for cid, pid, sname in EXP_A_CASES:
            m = eval_image(pid, sname, exp_a_out[arm][cid]["path"], exp_a_out[arm][cid]["dec_s"])
            m["case"] = cid
            cases_res.append(m)
        summary = {k: round(float(np.mean([r[k] for r in cases_res])), 4) for k in M_KEYS}
        res_a[arm] = dict(summary=summary, cases=cases_res)
        print(f"EXP_A {arm:22s}: {summary}", flush=True)

    # Score Experiment B
    per_pair_b = {}
    for key, pf in pair_flow.items():
        per_pair_b[key] = {}
        for k in (1, 2, 3, 4):
            fk = f"fixed{k}"
            per_pair_b[key][fk] = eval_image(pf["pid"], pf["style"], exp_b_out[key][fk]["path"], exp_b_out[key][fk]["dec_s"])

    all_keys_b = sorted(pair_flow.keys())
    std_map = {k: pair_flow[k]["std_steps"] for k in all_keys_b}
    inv_map = {k: pair_flow[k]["inv_steps"] for k in all_keys_b}
    res_b = {
        "n_unseen_pairs": len(all_keys_b),
        "step_distribution_orig": dict(sorted(Counter(std_map.values()).items())),
        "step_distribution_inv": dict(sorted(Counter(inv_map.values()).items())),
        "fixed1": eval_policy_selection(per_pair_b, all_keys_b, {k: 1 for k in all_keys_b}, M_KEYS),
        "fixed2": eval_policy_selection(per_pair_b, all_keys_b, {k: 2 for k in all_keys_b}, M_KEYS),
        "fixed3": eval_policy_selection(per_pair_b, all_keys_b, {k: 3 for k in all_keys_b}, M_KEYS),
        "fixed4": eval_policy_selection(per_pair_b, all_keys_b, {k: 4 for k in all_keys_b}, M_KEYS),
        "orig_joint": eval_policy_selection(per_pair_b, all_keys_b, std_map, M_KEYS),
        "orig_equal_budget_random": eval_equal_budget_random(per_pair_b, all_keys_b, std_map, M_KEYS),
        "inverted_5_minus_K": eval_policy_selection(per_pair_b, all_keys_b, inv_map, M_KEYS),
        "inverted_equal_budget_random": eval_equal_budget_random(per_pair_b, all_keys_b, inv_map, M_KEYS),
        "per_pair": {
            k: {
                "std_K": pair_flow[k]["std_steps"],
                "inv_K": pair_flow[k]["inv_steps"],
                "score": round(pair_flow[k]["score"], 4),
                "arms": per_pair_b[k],
            }
            for k in all_keys_b
        },
    }
    print("\n=== EXP_B SUMMARY (16 fresh unseen pairs) ===", flush=True)
    for nm in ("fixed1", "fixed4", "orig_joint", "orig_equal_budget_random", "inverted_5_minus_K", "inverted_equal_budget_random"):
        print(f"EXP_B {nm:28s}: {res_b[nm]}", flush=True)

    full_report = dict(
        fresh_photos=FRESH_PHOTOS,
        experiment_A_single_factor=res_a,
        experiment_B_independent_inverted=res_b,
        elapsed_s=round(time.perf_counter() - t0, 1),
    )
    (OUT_ROOT / "results_round3.json").write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Build crisp visual comparison grid for Experiment A (8 rows x 8 cols: Content | Style | S0..S5)
    T, gap, hdr = 220, 6, 38
    cols_meta = [
        ("原图 Content", "#153954"),
        ("风格 Style", "#516B80"),
        ("S0 A5(ρ0.6,α0.4)", "#6B7C8C"),
        ("S1 浅反演(ρ0.4)", "#4F89B8"),
        ("S2 高正交(α0.7)", "#2E75B6"),
        ("S3 +软掩码 M", "#1C6299"),
        ("S4 +锐化 M^1.5", "#0E4A7B"),
        ("S5 +背景潜空间", "#1B8A6B"),
    ]
    grid = Image.new("RGB", (8 * T + 7 * gap, hdr + 8 * T + 7 * gap), "white")
    dr = ImageDraw.Draw(grid)
    try:
        ff = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 15)
    except Exception:
        ff = ImageFont.load_default()
    for ci, (lbl, ch) in enumerate(cols_meta):
        x0 = ci * (T + gap)
        dr.rectangle([x0, 0, x0 + T - 1, hdr - 1], fill=ch)
        bb = dr.textbbox((0, 0), lbl, font=ff)
        dr.text((x0 + (T - (bb[2] - bb[0])) / 2, (hdr - (bb[3] - bb[1])) / 2 - 2), lbl, fill="white", font=ff)
    for ri, (cid, pid, sname) in enumerate(EXP_A_CASES):
        y0 = hdr + ri * (T + gap)
        paths = [photo_info[pid]["path"], style_info[sname]["path"]] + [exp_a_out[a][cid]["path"] for a in exp_a_arms]
        for ci, ip in enumerate(paths):
            im = ImageOps.fit(Image.open(ip).convert("RGB"), (T, T), method=Image.Resampling.LANCZOS)
            grid.paste(im, (ci * (T + gap), y0))
    grid.save(OUT_ROOT / "expA_single_factor_grid.jpg", quality=93)

    print(f"\nALL_ROUND3_GPU_DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
