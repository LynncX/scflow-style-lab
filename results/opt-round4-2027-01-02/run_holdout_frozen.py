#!/usr/bin/env python3
"""Reproducible Round-4 Frozen Holdout Blind Test & Strict 7-Arm Single-Factor Ablation.

Imports CG-DPFlow directly from ``joint/dual_path.py`` (non-invasive runtime hooks,
zero modification to frozen SHA-256 files) and evaluates the 10 unseen Holdout CSU
campus photos x {cubism, drip} = 20 pairs across 7 strict single-factor arms (140 imgs).
Supports per-image resume.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("XFORMERS_DISABLED", "1")

import clip
import kornia.metrics as km
import lpips
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, sobel

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("SCFLOW_DATA_ROOT", r"D:\Computer_Vision\scflow-style-lab"))
PKG_ROOT = DATA_ROOT / "third_party" / "scflow_pkg"
CKPT_PATH = DATA_ROOT / "ckpts" / "scflow_last.ckpt"
UNCLIP_PATH = DATA_ROOT / "ckpts" / "sd21-unclip-l.ckpt"
OUT_DIR = Path(os.environ.get("SCFLOW_ROUND4_OUT", r"D:\Computer_Vision\output\opt_round4_20270102\holdout_frozen_ablation"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT / "joint"))
sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(PKG_ROOT / "scflow"))

import policy as joint_policy
from dual_path import AttentionInjector, DualPathConfig, DualPathSamplerHook, get_profile
from scflow.trainer_module import TrainerModuleSCFlow

JOINT24 = {"01","02","03","04","05","06","07","09","10","11","12","13","14","15","22","23","24","26","27","30","33","36","37","38"}
DEV8 = {"03","09","12","18","25","30","33","38"}
R4_DEV = {"08","16","19","28"}
HOLDOUT_PHOTOS = ["17", "20", "21", "29", "31", "32", "34", "35", "39", "40"]
BRAND_NEW_6 = {"17", "20", "21", "29", "35", "40"}
M_KEYS = ("edge_f1", "blur_ssim", "lpips", "clip_content", "clip_style", "style_gain", "dec_s")

assert set(HOLDOUT_PHOTOS).isdisjoint(JOINT24 | DEV8 | R4_DEV), "Anti-leakage violation!"

STYLES = {
    "cubism": DATA_ROOT / "assets/image_samples/cubism_02316.png",
    "drip": DATA_ROOT / "assets/image_samples/drip_09728.png",
}
HOLDOUT_CASES = [(f"csu_{pid}_{s}", pid, s) for s in ("cubism", "drip") for pid in HOLDOUT_PHOTOS]

FROZEN_ARMS: List[Tuple[str, DualPathConfig]] = [
    ("H0_A5_Base", DualPathConfig(
        rho=0.60, alpha_early=0.40, alpha_late=0.40, alpha_power=1.0,
        cfg_early=6.2, cfg_late=6.2, cfg_rescale=0.0,
        neg_content_adm=0.0, neg_content_adm_late=-1.0,
        use_mask=False, mask_strength=0.0, mask_gamma=1.0,
        anchor_hf_weight=1.0, anchor_lf_weight=1.0, attn_enabled=False,
    )),
    ("H1_S3_LinearMask", DualPathConfig(
        rho=0.40, alpha_early=0.70, alpha_late=0.70, alpha_power=1.0,
        cfg_early=6.2, cfg_late=6.2, cfg_rescale=0.0,
        neg_content_adm=0.0, neg_content_adm_late=-1.0,
        use_mask=True, mask_strength=0.32, mask_gamma=1.0,
        anchor_hf_weight=1.0, anchor_lf_weight=1.0, attn_enabled=False,
    )),
    ("H2_Plus_DualAttn_Const", get_profile("expressive")),
    ("H3_Plus_BellSchedule", get_profile("balanced")),
    ("H4_Plus_FreqAnchor", DualPathConfig(
        rho=0.40, alpha_early=0.70, alpha_late=0.70, alpha_power=1.0,
        cfg_early=6.2, cfg_late=6.2, cfg_rescale=0.0,
        neg_content_adm=0.0, neg_content_adm_late=-1.0,
        use_mask=True, mask_strength=0.54, mask_gamma=0.90,
        anchor_hf_weight=1.45, anchor_lf_weight=0.48, anchor_blur_sigma=2.0,
        attn_enabled=True, attn_preset="dec_32_64", attn_mode="dual_blend",
        attn_bg_weight=0.96, attn_edge_weight=0.0, attn_mask_gamma=1.75,
        attn_tau=1.45, attn_schedule="bell", attn_uc_ratio=1.0,
    )),
    ("H5_Plus_StagedAlphaCFG", DualPathConfig(
        rho=0.40, alpha_early=0.50, alpha_late=1.45, alpha_power=1.3,
        cfg_early=5.8, cfg_late=7.6, cfg_rescale=0.18,
        neg_content_adm=0.0, neg_content_adm_late=-1.0,
        use_mask=True, mask_strength=0.54, mask_gamma=0.90,
        anchor_hf_weight=1.45, anchor_lf_weight=0.48, anchor_blur_sigma=2.0,
        attn_enabled=True, attn_preset="dec_32_64", attn_mode="dual_blend",
        attn_bg_weight=0.96, attn_edge_weight=0.0, attn_mask_gamma=1.75,
        attn_tau=1.45, attn_schedule="bell", attn_uc_ratio=1.0,
    )),
    ("H6_CG_DPFlow_Full", get_profile("fidelity")),
]


def photo_path(pid: str) -> Path:
    return DATA_ROOT / f"dataset/csu_campus_v1/content/csu_{pid}.png"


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
    sm = gaussian_filter(y, sigma=sigma, mode="reflect")
    gx = sobel(sm, axis=1, mode="reflect") / 4.0
    gy = sobel(sm, axis=0, mode="reflect") / 4.0
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    nms = np.zeros_like(mag)
    p = np.pad(mag, 1, mode="edge")
    keep = (
        (((ang < 22.5) | (ang >= 157.5)) & (mag >= p[1:-1, :-2]) & (mag >= p[1:-1, 2:]))
        | (((ang >= 22.5) & (ang < 67.5)) & (mag >= p[:-2, 2:]) & (mag >= p[2:, :-2]))
        | (((ang >= 67.5) & (ang < 112.5)) & (mag >= p[:-2, 1:-1]) & (mag >= p[2:, 1:-1]))
        | (((ang >= 112.5) & (ang < 157.5)) & (mag >= p[:-2, :-2]) & (mag >= p[2:, 2:]))
    )
    nms[keep] = mag[keep]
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
    with Image.open(img_path) as image:
        crop = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (768, 768), method=Image.Resampling.LANCZOS)
        rgb = np.asarray(crop.resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float64)
    y = np.einsum("hwc,c->hw", rgb, [0.299, 0.587, 0.114]) / 255.0
    return gaussian_filter(y, sigma=1.5, mode="reflect"), _canny_scipy(y, sigma=1.0, low=0.10, high=0.20)


def official_edge_f1_blur_ssim(ref_maps, gen_path: Path) -> Tuple[float, float]:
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
    b_ssim = float(km.ssim(torch.from_numpy(source.astype(np.float32))[None, None],
                           torch.from_numpy(blur_y.astype(np.float32))[None, None], window_size=11).mean().item())
    return f1, b_ssim


def load_rgb01(path: Path, device) -> torch.Tensor:
    with Image.open(path) as raw:
        im = ImageOps.fit(ImageOps.exif_transpose(raw).convert("RGB"), (512, 512), method=Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_model, clip_preprocess = clip.load("ViT-L/14", device=device)
    clip_model.eval()

    def enc_clip(p: Path) -> np.ndarray:
        with Image.open(p) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        with torch.no_grad():
            return clip_model.encode_image(clip_preprocess(im).unsqueeze(0).to(device)).float().cpu().numpy()[0]

    photo_info = {}
    for pid in HOLDOUT_PHOTOS:
        pp = photo_path(pid)
        c_np = enc_clip(pp)
        with Image.open(pp) as im:
            detail, edges = joint_policy.structure(im)
        photo_info[pid] = dict(path=pp, c=c_np, detail=detail, edges=edges, ref_maps=official_ref_maps(pp))
    style_info = {sname: dict(path=sp, s=enc_clip(sp)) for sname, sp in STYLES.items()}
    clip_model.cpu()
    torch.cuda.empty_cache()

    cfg_dir = PKG_ROOT / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for name in ("v2-1-stable-unclip-l-inference.yaml", "ViT-L-14_stats.th"):
        src = PKG_ROOT / name
        if src.exists() and not (cfg_dir / name).exists():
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

    module.model.to(device)
    pair_flow = {}
    for cid, pid, sname in HOLDOUT_CASES:
        ct = torch.from_numpy(photo_info[pid]["c"]).to(device=device, dtype=module.dtype).reshape(1, 1, 768)
        st = torch.from_numpy(style_info[sname]["s"]).to(device=device, dtype=module.dtype).reshape(1, 1, 768)
        x = torch.cat([ct, st], dim=-1)
        module.val_step_num = 2
        torch.manual_seed(2025)
        with torch.no_grad():
            pred = module.predict_forward(x, ode_method="midpoint")
        pair_flow[cid] = (pred[0, 0, :768].float().cpu().numpy(), pred[0, 0, 768:].float().cpu().numpy())
    module.model.cpu()
    torch.cuda.empty_cache()

    module.unclip_model.to(device)
    for nm in ("embedder", "model", "first_stage_model", "cond_stage_model"):
        getattr(module.unclip_model, nm).cpu()
    adm_content_map = {}
    for pid in HOLDOUT_PHOTOS:
        ct = torch.from_numpy(photo_info[pid]["c"]).to(device).reshape(1, 768)
        adm_c, _ = module.make_conditionings_from_embedding(ct, noise=0)
        adm_content_map[pid] = adm_c.detach().cpu()

    injector = AttentionInjector(module.unclip_model.model.diffusion_model)
    hook = DualPathSamplerHook(module, injector)
    hook.merge_fn = merge_slerp_ortho

    arm_outputs: Dict[str, Dict[str, dict]] = {name: {} for name, _ in FROZEN_ARMS}
    style_inv_times: Dict[str, float] = {}
    for arm_name, cfg in FROZEN_ARMS:
        arm_dir = OUT_DIR / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        t_enc = max(1, min(cfg.ddim_steps - 1, int(round(cfg.rho * cfg.ddim_steps))))
        for cid, pid, sname in HOLDOUT_CASES:
            out_p = arm_dir / f"{cid}.png"
            meta_p = arm_dir / f"{cid}.json"
            if out_p.exists() and meta_p.exists():
                arm_outputs[arm_name][cid] = dict(path=out_p, **json.loads(meta_p.read_text(encoding="utf-8")))
                continue
            pi, si, (p0, p1) = photo_info[pid], style_info[sname], pair_flow[cid]
            style_inv_s = 0.0
            if cfg.attn_enabled:
                bank, style_inv_s = hook.precompute_style_bank(
                    sname, str(si["path"]), t_enc, cfg.ddim_steps, cfg.attn_preset, cfg.negative_prompt, device, 512, 512
                )
                injector.style_bank = bank
                style_inv_times[f"{sname}_{t_enc}_{cfg.attn_preset}"] = round(style_inv_s, 3)
            else:
                injector.style_bank = {}
            hook.cfg, hook.edges = cfg, (pi["edges"] if cfg.use_mask else None)
            hook.p0, hook.p1, hook.c_np, hook.s_np = p0, p1, pi["c"], si["s"]
            hook.adm_content = adm_content_map[pid]
            target_t = torch.from_numpy(merge_slerp_ortho(p0, p1, pi["c"], si["s"], cfg.alpha_early)).to(device).reshape(1, 768)
            torch.manual_seed(2025)
            torch.cuda.manual_seed_all(2025)
            torch.cuda.synchronize(device)
            td0 = time.perf_counter()
            module.get_sample_to_vis(
                target_t, path=str(out_p), device=device, output_size=512,
                ddim_steps=cfg.ddim_steps, scale=cfg.cfg_early, prompt=cfg.prompt,
                negative_prompt=cfg.negative_prompt, sampler_type="ddim", use_ddim_inv=True,
                content_image_path=str(pi["path"]), sdedit_strength=cfg.rho, cfg_rescale=cfg.cfg_rescale,
            )
            torch.cuda.synchronize(device)
            dec_s = time.perf_counter() - td0
            hook.history, hook.mask, injector.style_bank = [], None, {}
            rec = dict(dec_s=round(dec_s, 4), style_inv_s=round(style_inv_s, 4))
            meta_p.write_text(json.dumps(rec), encoding="utf-8")
            arm_outputs[arm_name][cid] = dict(path=out_p, **rec)

    hook.uninstall()
    injector.uninstall()
    del module
    gc.collect()
    torch.cuda.empty_cache()

    clip_model.to(device)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    def summarize(rows: List[dict]) -> dict:
        return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in M_KEYS}

    results = {}
    for arm_name, cfg in FROZEN_ARMS:
        cases_res = []
        for cid, pid, sname in HOLDOUT_CASES:
            pi, si = photo_info[pid], style_info[sname]
            gp = arm_outputs[arm_name][cid]["path"]
            g_np = enc_clip(gp)
            with torch.no_grad():
                lp_v = float(lpips_fn(load_rgb01(pi["path"], device) * 2 - 1, load_rgb01(gp, device) * 2 - 1).item())
            f1_v, bssim_v = official_edge_f1_blur_ssim(pi["ref_maps"], gp)
            cs = cos_np(g_np, si["s"])
            cases_res.append(dict(
                edge_f1=f1_v, blur_ssim=bssim_v, lpips=lp_v,
                clip_content=cos_np(g_np, pi["c"]), clip_style=cs,
                style_gain=cs - cos_np(pi["c"], si["s"]),
                dec_s=arm_outputs[arm_name][cid]["dec_s"],
                case=cid, photo=pid, style=sname, brand_new_6=pid in BRAND_NEW_6,
            ))
        results[arm_name] = dict(
            config=asdict(cfg),
            summary=summarize(cases_res),
            summary_cubism=summarize([r for r in cases_res if r["style"] == "cubism"]),
            summary_drip=summarize([r for r in cases_res if r["style"] == "drip"]),
            summary_brand_new_6=summarize([r for r in cases_res if r["brand_new_6"]]),
            cases=cases_res,
        )

    report = dict(
        experiment="opt_round4_2027_01_02_cg_dpflow_holdout",
        method_name="CG-DPFlow (Contour-Guarded Dual-Path SCFlow)",
        dev_photos=sorted(R4_DEV),
        holdout_photos=HOLDOUT_PHOTOS,
        brand_new_6_photos=sorted(BRAND_NEW_6),
        n_holdout_pairs=len(HOLDOUT_CASES),
        n_generated_images=len(FROZEN_ARMS) * len(HOLDOUT_CASES),
        style_inv_times_s=style_inv_times,
        arms=results,
        elapsed_s=round(time.perf_counter() - t0, 1),
    )
    (OUT_DIR / "results_round4_holdout.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
