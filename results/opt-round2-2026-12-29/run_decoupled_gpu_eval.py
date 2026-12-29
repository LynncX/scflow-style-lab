#!/usr/bin/env python3
"""RTX 4060 evaluation comparing A5, Captain's Joint Tight Contour Protection,
Our Decoupled Sharp-Mask + Distance-Adaptive Alpha, and Decoupled + LAB Alignment.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XFORMERS_DISABLED", "1")

import clip
import lpips
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

REPO_ROOT = Path(r"D:\Computer_Vision\scflow-style-lab")
PKG_ROOT = REPO_ROOT / "third_party" / "scflow_pkg"
CKPT_PATH = REPO_ROOT / "ckpts" / "scflow_last.ckpt"
UNCLIP_PATH = REPO_ROOT / "ckpts" / "sd21-unclip-l.ckpt"
OUT_ROOT = Path(r"D:\Computer_Vision\output\opt_round2_20261229\gpu_decoupled")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(PKG_ROOT / "scflow"))
from scflow.trainer_module import TrainerModuleSCFlow

CASES = [
    ("csu_03_cubism", REPO_ROOT / "dataset/csu_campus_v1/content/csu_03.png", REPO_ROOT / "assets/image_samples/cubism_02316.png"),
    ("csu_18_drip",   REPO_ROOT / "dataset/csu_campus_v1/content/csu_18.png", REPO_ROOT / "assets/image_samples/drip_09728.png"),
    ("csu_25_cubism", REPO_ROOT / "dataset/csu_campus_v1/content/csu_25.png", REPO_ROOT / "assets/image_samples/cubism_02316.png"),
    ("csu_30_drip",   REPO_ROOT / "dataset/csu_campus_v1/content/csu_30.png", REPO_ROOT / "assets/image_samples/drip_09728.png"),
]

NEG_PROMPT = "photograph, photorealistic, raw photo, blurry, distorted, watermark"
CFG_SCALE = 6.2
DDIM_STEPS = 25
S_BOUNDS = (0.21658441424369812, 0.5501133799552917)  # exact captain calibration bounds


def unit_np(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def cos_np(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def compute_structure_mask(img_path: Path) -> tuple[float, float, np.ndarray]:
    with Image.open(img_path) as raw:
        gray = ImageOps.fit(ImageOps.exif_transpose(raw).convert("L"), (768, 768), method=Image.Resampling.LANCZOS)
    def grad(r):
        y = np.asarray(gray.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) / 255.0
        return np.hypot(*np.gradient(y))
    coherence = np.sqrt(grad(1.0) * grad(3.0))
    detail = float(np.log1p(coherence * 32.0).mean())
    s_norm = float(np.clip((detail - S_BOUNDS[0]) / (S_BOUNDS[1] - S_BOUNDS[0]), 0.0, 1.0))
    patches = coherence.reshape(96, 8, 96, 8)
    pooled = 0.65 * patches.max(axis=(1, 3)) + 0.35 * patches.mean(axis=(1, 3))
    mask = np.clip((pooled - 0.008) / 0.085, 0.0, 1.0)
    smooth = Image.fromarray(np.rint(mask * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(0.7))
    return detail, s_norm, np.asarray(smooth, dtype=np.float32) / 255.0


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


def lab_chroma_align(gen_path: Path, style_path: Path, out_path: Path, beta: float = 0.25) -> None:
    """Gentle CIELAB a*/b* mean-std alignment toward style reference (keeps L* luminance untouched)."""
    from PIL import ImageCms
    srgb = ImageCms.createProfile("sRGB")
    labp = ImageCms.createProfile("LAB")
    to_lab = ImageCms.buildTransformFromOpenProfiles(srgb, labp, "RGB", "LAB")
    to_rgb = ImageCms.buildTransformFromOpenProfiles(labp, srgb, "LAB", "RGB")
    g_im = Image.open(gen_path).convert("RGB")
    s_im = Image.open(style_path).convert("RGB").resize(g_im.size, Image.Resampling.LANCZOS)
    g_lab = np.asarray(ImageCms.applyTransform(g_im, to_lab), dtype=np.float32)
    s_lab = np.asarray(ImageCms.applyTransform(s_im, to_lab), dtype=np.float32)
    res = g_lab.copy()
    for ch in (1, 2):  # a*, b* only; preserve L* structure
        gm, gs = g_lab[:, :, ch].mean(), max(g_lab[:, :, ch].std(), 1.0)
        sm, ss = s_lab[:, :, ch].mean(), max(s_lab[:, :, ch].std(), 1.0)
        aligned = (g_lab[:, :, ch] - gm) * (ss / gs) + sm
        res[:, :, ch] = np.clip((1.0 - beta) * g_lab[:, :, ch] + beta * aligned, 0, 255)
    out_im = ImageCms.applyTransform(Image.fromarray(np.rint(res).astype("uint8"), mode="LAB"), to_rgb)
    out_im.save(out_path)


def lab_hellinger(path_a: Path, path_b: Path) -> float:
    from PIL import ImageCms
    srgb = ImageCms.createProfile("sRGB")
    labp = ImageCms.createProfile("LAB")
    to_lab = ImageCms.buildTransformFromOpenProfiles(srgb, labp, "RGB", "LAB")
    la = np.asarray(ImageCms.applyTransform(Image.open(path_a).convert("RGB").resize((256, 256)), to_lab), dtype=np.float32)
    lb = np.asarray(ImageCms.applyTransform(Image.open(path_b).convert("RGB").resize((256, 256)), to_lab), dtype=np.float32)
    ds = []
    for ch in range(3):
        ha, _ = np.histogram(la[:, :, ch], bins=32, range=(0, 256), density=False)
        hb, _ = np.histogram(lb[:, :, ch], bins=32, range=(0, 256), density=False)
        pa = ha / max(ha.sum(), 1)
        pb = hb / max(hb.sum(), 1)
        bc = float(np.sum(np.sqrt(pa * pb)))
        ds.append(math.sqrt(max(0.0, 1.0 - bc)))
    return float(np.mean(ds))


class GuardedHook:
    def __init__(self, sampler):
        self.orig_encode = sampler.encode
        self.orig_p_sample = sampler.p_sample_ddim
        sampler.encode = self.invert
        sampler.p_sample_ddim = self.reverse
        self.edges = None
        self.strength = 0.0
        self.decay_floor = 0.22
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
        if self.strength > 0.0 and self.mask is not None and 0 <= index < total:
            frac = self.decay_floor + (1.0 - self.decay_floor) * (index / max(1, total - 1))
            w = (self.mask * (self.strength * frac)).to(dtype=latent.dtype)
            latent = latent + (self.history[index].to(dtype=latent.dtype) - latent) * w
        return latent, clean


def load_rgb01(path: Path, device) -> torch.Tensor:
    with Image.open(path) as raw:
        im = ImageOps.fit(raw.convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)


def compute_ssim_edge(c01: torch.Tensor, g01: torch.Tensor) -> tuple[float, float]:
    import kornia.metrics as km
    cs = F.interpolate(c01, size=(256, 256), mode="bilinear", align_corners=False)
    gs = F.interpolate(g01, size=(256, 256), mode="bilinear", align_corners=False)
    ssim_v = float(km.ssim(cs, gs, window_size=11).mean().item())
    wg = torch.tensor([0.299, 0.587, 0.114], device=c01.device).view(1, 3, 1, 1)
    cg, gg = (cs * wg).sum(1, keepdim=True), (gs * wg).sum(1, keepdim=True)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=c01.device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    ce = torch.sqrt(F.conv2d(cg, kx, padding=1) ** 2 + F.conv2d(cg, ky, padding=1) ** 2 + 1e-8).flatten()
    ge = torch.sqrt(F.conv2d(gg, kx, padding=1) ** 2 + F.conv2d(gg, ky, padding=1) ** 2 + 1e-8).flatten()
    return ssim_v, float(F.cosine_similarity(ce.unsqueeze(0), ge.unsqueeze(0)).item())


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[decoupled] Device={device}", flush=True)

    # 1. Encode CLIP features
    clip_model, clip_preprocess = clip.load("ViT-L/14", device=device)
    clip_model.eval()
    def enc_clip(p: Path) -> np.ndarray:
        with Image.open(p) as raw:
            im = raw.convert("RGB")
        with torch.no_grad():
            return clip_model.encode_image(clip_preprocess(im).unsqueeze(0).to(device)).float().cpu().numpy()[0]

    case_info = {}
    for cid, cp, sp in CASES:
        c_np, s_np = enc_clip(cp), enc_clip(sp)
        detail, s_norm, edges = compute_structure_mask(cp)
        d_clip = 1.0 - cos_np(c_np, s_np)
        case_info[cid] = dict(cp=cp, sp=sp, c=c_np, s=s_np, detail=detail, s_norm=s_norm, edges=edges, d_clip=d_clip,
                              orig_style_cos=cos_np(c_np, s_np))
    clip_model.cpu()
    torch.cuda.empty_cache()

    # 2. Load SCFlow + UnCLIP once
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

    # Precompute Midpoint 2-step flow endpoints once per case
    module.val_step_num = 2
    module.model.to(device)
    for cid, info in case_info.items():
        ct = torch.from_numpy(info["c"]).to(device=device, dtype=module.dtype).reshape(1, 1, 768)
        st = torch.from_numpy(info["s"]).to(device=device, dtype=module.dtype).reshape(1, 1, 768)
        torch.manual_seed(2025)
        with torch.no_grad():
            pred = module.predict_forward(torch.cat([ct, st], dim=-1), ode_method="midpoint")
        info["p0"] = pred[0, 0, :768].float().cpu().numpy()
        info["p1"] = pred[0, 0, 768:].float().cpu().numpy()
    module.model.cpu()
    torch.cuda.empty_cache()

    guard = GuardedHook(module.sampler)

    configs = ["C0_A5_Base", "C1_Joint_Tight", "C2_Decoupled_Sharp", "C3_Decoupled_LAB"]
    outputs = {cfg: {} for cfg in configs}

    for cfg_name in configs:
        (OUT_ROOT / cfg_name).mkdir(parents=True, exist_ok=True)
        for cid, info in case_info.items():
            out_p = OUT_ROOT / cfg_name / f"{cid}.png"
            if cfg_name == "C3_Decoupled_LAB":
                # Deterministic post-step on C2 output
                t_a = time.perf_counter()
                lab_chroma_align(outputs["C2_Decoupled_Sharp"][cid]["path"], info["sp"], out_p, beta=0.25)
                outputs[cfg_name][cid] = dict(path=out_p, dec_s=outputs["C2_Decoupled_Sharp"][cid]["dec_s"] + (time.perf_counter() - t_a),
                                              alpha=outputs["C2_Decoupled_Sharp"][cid]["alpha"],
                                              strength=outputs["C2_Decoupled_Sharp"][cid]["strength"])
                continue

            if cfg_name == "C0_A5_Base":
                alpha = 0.40
                s_str = 0.60
                guard.edges = None
                guard.strength = 0.0
                guard.decay_floor = 0.22
            elif cfg_name == "C1_Joint_Tight":
                alpha = 0.50
                D = 8 + round(4 * info["s_norm"])
                s_str = D / 25.0
                guard.edges = info["edges"]
                guard.strength = 0.44 - 0.10 * info["s_norm"]
                guard.decay_floor = 0.22
            elif cfg_name == "C2_Decoupled_Sharp":
                # Distance-adaptive ortho alpha + global 0.58 + sharpened strong-edge-only mask!
                alpha = float(np.clip(0.35 + 0.35 * info["d_clip"], 0.40, 0.65))
                s_str = 0.58
                sharp_m = np.power(np.clip((info["edges"] - 0.15) / 0.85, 0.0, 1.0), 1.5).astype(np.float32)
                guard.edges = sharp_m
                guard.strength = 0.36
                guard.decay_floor = 0.15

            target_t = torch.from_numpy(merge_slerp_ortho(info["p0"], info["p1"], info["c"], info["s"], alpha)).to(device).reshape(1, 768)
            torch.manual_seed(2025)
            torch.cuda.manual_seed_all(2025)
            torch.cuda.synchronize(device)
            td0 = time.perf_counter()
            module.get_sample_to_vis(
                target_t, path=str(out_p), device=device, output_size=512,
                ddim_steps=DDIM_STEPS, scale=CFG_SCALE, prompt="", negative_prompt=NEG_PROMPT,
                sampler_type="ddim", use_ddim_inv=True, content_image_path=str(info["cp"]),
                sdedit_strength=s_str,
            )
            torch.cuda.synchronize(device)
            dec_s = time.perf_counter() - td0
            guard.history = []
            guard.mask = None
            outputs[cfg_name][cid] = dict(path=out_p, dec_s=dec_s, alpha=round(alpha, 3), strength=round(s_str, 3))
            print(f"[{cfg_name}] {cid} alpha={alpha:.3f} s={s_str:.2f} {dec_s:.1f}s", flush=True)

    del module
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Evaluate all 16 outputs with CLIP + LPIPS + SSIM + Edge-Sim + LAB Hellinger
    clip_model.to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    results = {}
    for cfg_name in configs:
        per_case = []
        for cid, info in case_info.items():
            op = outputs[cfg_name][cid]["path"]
            g_np = enc_clip(op)
            c01 = load_rgb01(info["cp"], device)
            g01 = load_rgb01(op, device)
            with torch.no_grad():
                lp_v = float(lpips_fn(c01 * 2 - 1, g01 * 2 - 1).item())
            ssim_v, edge_v = compute_ssim_edge(c01, g01)
            c_style = cos_np(g_np, info["s"])
            s_gain = c_style - info["orig_style_cos"]
            c_cont = cos_np(g_np, info["c"])
            lab_d = lab_hellinger(op, info["sp"])
            per_case.append(dict(
                case=cid, clip_style=c_style, style_gain=s_gain, clip_content=c_cont,
                lpips=lp_v, ssim=ssim_v, edge_sim=edge_v, lab_hellinger_style=lab_d,
                alpha=outputs[cfg_name][cid]["alpha"], s=outputs[cfg_name][cid]["strength"],
                dec_s=outputs[cfg_name][cid]["dec_s"],
            ))
        summary = {
            k: round(float(np.mean([r[k] for r in per_case])), 4)
            for k in ("clip_style", "style_gain", "clip_content", "lpips", "ssim", "edge_sim", "lab_hellinger_style", "dec_s")
        }
        results[cfg_name] = dict(summary=summary, cases=per_case)
        print(f"SUMMARY {cfg_name:20s}: {summary}", flush=True)

    (OUT_ROOT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Build crisp 4x6 comparison visual (Content | Style | C0 | C1 | C2 | C3)
    T, gap, hdr = 280, 8, 42
    cols_meta = [
        ("原图 Content", "#153954"),
        ("风格参考 Style", "#516B80"),
        ("A5 基线 (s=0.60)", "#4F89B8"),
        ("Joint 紧保护 (s≤0.48)", "#516B80"),
        ("解耦锐化掩码 (Ours+)", "#1C6299"),
        ("解耦 + LAB 色调对齐", "#1B8A6B"),
    ]
    W = 6 * T + 5 * gap
    H = hdr + 4 * T + 3 * gap
    grid = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(grid)
    try:
        ff = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 18)
    except Exception:
        ff = ImageFont.load_default()
    for ci, (lbl, ch) in enumerate(cols_meta):
        x0 = ci * (T + gap)
        dr.rectangle([x0, 0, x0 + T - 1, hdr - 1], fill=ch)
        bb = dr.textbbox((0, 0), lbl, font=ff)
        dr.text((x0 + (T - (bb[2] - bb[0])) / 2, (hdr - (bb[3] - bb[1])) / 2 - 2), lbl, fill="white", font=ff)

    for ri, (cid, cp, sp) in enumerate(CASES):
        y0 = hdr + ri * (T + gap)
        row_paths = [cp, sp] + [outputs[c][cid]["path"] for c in configs]
        for ci, ip in enumerate(row_paths):
            im = Image.open(ip).convert("RGB").resize((T, T), Image.Resampling.LANCZOS)
            grid.paste(im, (ci * (T + gap), y0))
    grid.save(OUT_ROOT / "compare_decoupled.jpg", quality=95)
    print(f"ALL_DECOUPLED_DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
